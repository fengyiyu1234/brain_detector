import gzip
import json
import os
import struct
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from src.validation import atlas
from src.validation import coloc_common as cc
from src.validation.coloc_confusion import main as confusion_main
from src.validation.sample_coloc import ChannelTiles, display_tile, order_items, read_rows

TF = ["Sox9", "Olig2"]
SOMA = ["GFP", "RFP"]


def write_nifti(path, data, zoom):
    """Minimal NIfTI-1 writer for tests (Fortran order, little endian)."""
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 8)          # int32
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 1.0, *zoom, 1, 1, 1, 1)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<2f", header, 112, 1.0, 0.0)
    header[344:348] = b"n+1\0"
    raw = bytes(header) + np.asarray(data, dtype="<i4").tobytes(order="F")
    with gzip.open(path, "wb") as f:
        f.write(raw)


ONTOLOGY = {"msg": [{"id": 997, "acronym": "root", "children": [
    {"id": 695, "acronym": "CTXpl", "children": [
        {"id": 315, "acronym": "Isocortex", "children": []},
        {"id": 698, "acronym": "OLF", "children": [{"id": 507, "acronym": "MOB", "children": []}]}]},
    {"id": 343, "acronym": "BS", "children": []}]}]}


class AtlasTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.onto_path = os.path.join(self.tmp, "onto.json")
        with open(self.onto_path, "w") as f:
            json.dump(ONTOLOGY, f)

    def test_nifti_round_trip(self):
        data = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
        path = os.path.join(self.tmp, "a.nii.gz")
        write_nifti(path, data, (20, 20, 20))
        back, zoom = atlas.read_nifti(path)
        np.testing.assert_array_equal(back, data)
        np.testing.assert_allclose(zoom, [20, 20, 20])

    def test_region_spec(self):
        onto = atlas.Ontology(self.onto_path)
        spec = atlas.RegionSpec(onto, ["CTXpl"], [507])
        np.testing.assert_array_equal(spec.contains([695, 315, 698, 507, 343, 0]),
                                      [True, True, True, False, False, False])
        self.assertTrue(atlas.RegionSpec(None).whole)
        with self.assertRaises(KeyError):
            atlas.RegionSpec(onto, ["nope"])

    def make_run(self, reposition="", centroid_dir=None, shift_rows=False):
        run = os.path.join(self.tmp, "run")
        os.makedirs(os.path.join(run, "cell_registration", "neuron_GFP"), exist_ok=True)
        cent = centroid_dir or os.path.join(self.tmp, "res", "7_colocalization", "cell_centroids")
        os.makedirs(cent, exist_ok=True)
        cfg = {"sample": {"name": "S", "reposition_plan": reposition},
               "cells": {"cell_centroids_dir": cent, "voxel_size_um": [0.65, 0.65, 8], "offset_px": [10, -5, 1]}}
        with open(os.path.join(run, "S_guided.yaml"), "w") as f:
            import yaml
            yaml.safe_dump(cfg, f)
        labels = np.zeros((10, 10, 10), dtype=np.int32)
        labels[2, 3, 4] = 315
        write_nifti(os.path.join(run, "S_labels_in_sample.nii.gz"), labels, (20, 20, 20))
        pd.DataFrame(dict(cx=[1.0, 2.0], cy=[3.0, 4.0], z=[5, 6], coloc_id=["c1", "c2"])).to_csv(
            os.path.join(cent, "ob_neuron_GFP.csv"), index=False)
        reg = pd.DataFrame([[1.0 + shift_rows, 3.0, 5, 0, 0, 0, 0, 0, "", 315],
                            [2.0, 4.0, 6, 0, 0, 0, 0, 0, "", 698]])
        reg.to_csv(os.path.join(run, "cell_registration", "neuron_GFP", "cell_registration.csv"),
                   header=False, index=False)
        return run, cent

    def test_registration_lookup(self):
        run_dir, cent = self.make_run()
        config = {"paths": {"pATHRESULT": os.path.join(self.tmp, "res")},
                  "detection_params": {"xy_resolution_um": 0.65, "z_resolution_um": 8}}
        run = atlas.RegistrationRun(run_dir, config)
        # voxel (2, 3, 4): x = 2*20/0.65 - 10, y = 3*20/0.65 + 5, z = 4*20/8 - 1
        g = np.array([[2 * 20 / 0.65 - 10, 3 * 20 / 0.65 + 5, 4 * 20 / 8 - 1]])
        self.assertEqual(run.region_at(g)[0], 315)
        self.assertEqual(run.region_at(g + [0, 0, 3])[0], 0)       # 3 layers = 24 um: next voxel
        regions = run.cell_regions()
        self.assertEqual(dict(zip(regions.coloc_id, regions.region_id)), {"c1": 315, "c2": 698})
        bad = dict(config, paths={"pATHRESULT": os.path.join(self.tmp, "other")})
        with self.assertRaises(ValueError):
            atlas.RegistrationRun(run_dir, bad)
        with self.assertRaises(ValueError):
            atlas.RegistrationRun(run_dir, dict(config, detection_params={"xy_resolution_um": 2.6,
                                                                          "z_resolution_um": 8}))

    def test_registration_refusals(self):
        run_dir, _ = self.make_run(shift_rows=True)
        with self.assertRaises(ValueError):
            atlas.RegistrationRun(run_dir).cell_regions()
        run_dir, _ = self.make_run(reposition="plan.json")
        with self.assertRaises(ValueError):
            atlas.RegistrationRun(run_dir)

    def test_to_local(self):
        local = atlas.to_local("/rsstu/users/t/tekaeser/Chlamydia/Fengyi/x")
        other = atlas.to_local("X:/Fengyi/x")
        self.assertIn(local, ("X:/Fengyi/x", "/rsstu/users/t/tekaeser/Chlamydia/Fengyi/x"))
        self.assertTrue(atlas.same_path(local, other))


class StrataTest(unittest.TestCase):
    def test_class_parsing(self):
        p = cc.parse_cell_class("neuron_GFP_Olig2_RFP_Sox9", SOMA, TF)
        self.assertEqual(p, dict(form="neuron", color="GFP+RFP", tf={"Sox9": 1, "Olig2": 1}))
        self.assertEqual(cc.stratum_key("glia", {"Sox9": 0, "Olig2": 1}), "glia|Sox9-Olig2+")
        self.assertEqual(len(cc.all_strata(TF)), 8)
        alloc = {"default": 10, "neuron|Sox9-Olig2-": 30}
        self.assertEqual(cc.allocation_for("neuron|Sox9-Olig2-", alloc), 30)
        self.assertEqual(cc.allocation_for("neuron|Sox9-Olig2-|GFP", alloc), 30)
        self.assertEqual(cc.allocation_for("glia|Sox9-Olig2-", alloc), 10)

    def test_systematic_sample(self):
        rng = np.random.default_rng(1)
        hits = np.zeros(100)
        for _ in range(4000):
            idx = cc.systematic_sample(100, 7, rng)
            self.assertEqual(len(set(idx)), 7)
            self.assertLessEqual(np.diff(idx).max(), 15)            # spread along the order
            hits[idx] += 1
        np.testing.assert_allclose(hits / 4000, 0.07, atol=0.02)   # equal probability n/N
        np.testing.assert_array_equal(cc.systematic_sample(5, 10, rng), np.arange(5))

    def test_classes(self):
        self.assertEqual(cc.tsc_class("neuron", 1, 0), "astro")
        self.assertEqual(cc.tsc_class("neuron", 0, 0), "non_glia")
        self.assertEqual(cc.tsc_class("glia", 0, 0), "glia_neg")
        a = cc.empty_answer(TF)
        self.assertFalse(cc.answer_complete(a))
        a["markers"] = {"Sox9": "-", "Olig2": "-"}
        self.assertTrue(cc.needs_morphology(a))
        self.assertFalse(cc.answer_complete(a))
        a["morphology"] = "glia"
        self.assertTrue(cc.answer_complete(a))
        self.assertEqual(cc.truth_class(a, TF), "glia_neg")
        a["markers"]["Olig2"] = "+"
        self.assertEqual(cc.truth_class(a, TF), "oligo")
        a["markers"]["Sox9"] = "?"
        self.assertIsNone(cc.truth_class(a, TF))
        self.assertEqual(cc.truth_class({"cell": "not_cell"}, TF), cc.NOT_CELL)
        self.assertEqual(cc.class_order(["Sox9"]), ["Sox9+", "glia|Sox9-", "neuron|Sox9-"])

    def test_weighting(self):
        # Stratum A: 900 cells, 2 reviewed (1 right). Stratum B: 100 cells, 2 reviewed (both right).
        rows = [dict(stratum="A", truth="x", pred="x"), dict(stratum="A", truth="y", pred="x"),
                dict(stratum="B", truth="y", pred="y"), dict(stratum="B", truth="y", pred="y")]
        mat = cc.weighted_matrix(rows, ["x", "y"], ["x", "y"], {"A": 900, "B": 100})
        np.testing.assert_allclose(mat, [[0.45, 0], [0.45, 0.10]])
        m = {r["cls"]: r for r in cc.class_metrics(mat, ["x", "y"], ["x", "y"])}
        self.assertAlmostEqual(m["x"]["precision"], 0.5)
        self.assertAlmostEqual(m["y"]["recall"], 0.10 / 0.55)
        # Two samples count the same however many cells they have.
        pooled = cc.pooled_matrix({"s1": rows[:1], "s2": rows[2:3]}, ["x", "y"], ["x", "y"],
                                  {"s1": {"A": 10 ** 6}, "s2": {"B": 10}})
        np.testing.assert_allclose(pooled, [[0.5, 0], [0, 0.5]])
        rates = cc.marker_metrics_from(np.array([[0.1, 0.1], [0.2, 0.6]]))
        self.assertAlmostEqual(rates["sensitivity"], 0.5)
        self.assertAlmostEqual(rates["ppv"], 1 / 3)


class OrderTest(unittest.TestCase):
    def test_repeats(self):
        items = [dict(folder_id=f"f{i}", sample="s") for i in range(40)]
        session, key = order_items(items, 0.1, np.random.default_rng(3))
        self.assertEqual(len(session), 44)
        seen = []
        for s in session:
            k = key[s["item_id"]]
            if k["repeat_of"]:
                self.assertIn(k["repeat_of"], seen)
                self.assertEqual(key[k["repeat_of"]]["folder_id"], k["folder_id"])
            seen.append(s["item_id"])
        self.assertEqual(len({s["folder"] for s in session}), 40)

    def test_display_tile(self):
        geo = {"a": ((0, 0), 0, 0, 0), "b": ((0, 1), 1800, 0, 0)}
        self.assertEqual(display_tile(geo, 2048, 1950, 1000, "a"), "b")
        self.assertEqual(display_tile(geo, 2048, 500, 1000, "b"), "a")


class ImageTest(unittest.TestCase):
    def test_partial_read_and_shift(self):
        tmp = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        tile_dir = os.path.join(tmp, "img", "100", "100_200")
        os.makedirs(tile_dir)
        planes = []
        for k in range(6):
            plane = rng.integers(0, 60000, size=(300, 260), dtype=np.uint16)
            planes.append(plane)
            tifffile.imwrite(os.path.join(tile_dir, f"100_200_{k:03d}.tiff"), plane,
                             compression="packbits", rowsperstrip=32)
        path = os.path.join(tile_dir, "100_200_002.tiff")
        np.testing.assert_array_equal(read_rows(path, 40, 120, 30, 90), planes[2][40:120, 30:90])
        edge = read_rows(path, -10, 20, 250, 270)                       # padded outside the plane
        np.testing.assert_array_equal(edge[10:, :10], planes[2][:20, 250:])
        self.assertEqual(edge[:10].max(), 0)

        res = os.path.join(tmp, "res")
        os.makedirs(os.path.join(res, "3_2d_aligned"))
        with open(os.path.join(res, "3_2d_aligned", "100_200_offsets.json"), "w") as f:
            json.dump({"RFP": {"dx": 0, "dy": 0, "dz": 1, "z_profile": [[1, 3.0, -2.0], [10, 3.0, -2.0]]}}, f)
        reader = ChannelTiles("RFP", os.path.join(tmp, "img"), res, min_bytes=0)
        crop = np.stack([reader.read_plane(s) for s in reader.crop_plan("100_200", 3, 5, 50, 60, 40, 50)])
        # aligned layer 3 = raw_z 2 = file index 1 (raw_z = index + 1); aligned x = raw x + 3, y = raw y - 2
        np.testing.assert_array_equal(crop[0], planes[1][52:62, 37:47])
        np.testing.assert_array_equal(crop[1], planes[2][52:62, 37:47])


class ConfusionTest(unittest.TestCase):
    def test_end_to_end(self):
        tmp = tempfile.mkdtemp()
        items, answers = {}, {}
        k = 0

        def add(sample, stratum, tf, form, markers, morph=None, cell="one", repeat_of=None):
            nonlocal k
            k += 1
            item_id = f"c{k:04d}"
            items[item_id] = dict(folder_id=f"x{k}", sample=sample, group=sample[0], stratum=stratum,
                                  coloc_id=item_id, cell_class="", form=form, color="GFP", tf=tf, tile="t",
                                  repeat_of=repeat_of)
            answer = dict(cell=cell, markers=markers, morphology=morph, note="")
            answers[item_id] = dict(item_id=item_id, status="done", answer=answer, blind=answer, revealed=False)
            return item_id

        pos = {"Sox9": 1, "Olig2": 0}
        neg = {"Sox9": 0, "Olig2": 0}
        for s in ("A1", "B1"):
            add(s, "neuron|Sox9+Olig2-", pos, "neuron", {"Sox9": "+", "Olig2": "-"})
            add(s, "neuron|Sox9+Olig2-", pos, "neuron", {"Sox9": "-", "Olig2": "-"}, "neuron")
            first = add(s, "neuron|Sox9-Olig2-", neg, "neuron", {"Sox9": "-", "Olig2": "-"}, "neuron")
            add(s, "neuron|Sox9-Olig2-", neg, "neuron", {"Sox9": "-", "Olig2": "-"}, "neuron", repeat_of=first)
        session = dict(tf_channels=TF, soma_channels=SOMA, items=[dict(item_id=i, folder=f"items/{v['folder_id']}")
                                                                  for i, v in items.items()])
        pops = {"neuron|Sox9+Olig2-": 100, "neuron|Sox9-Olig2-": 900}
        key = dict(samples={s: dict(group=s[0], populations=pops) for s in ("A1", "B1")}, items=items)
        cc.write_json(os.path.join(tmp, "session.json"), session)
        cc.write_json(os.path.join(tmp, "key.json"), key)
        for item_id, record in answers.items():
            cc.save_answer(tmp, item_id, record)
        confusion_main([tmp, "--n-boot", "50"])
        res = os.path.join(tmp, "results")
        metrics = pd.read_csv(os.path.join(res, "class_metrics.csv"))
        astro = metrics[(metrics.scope == "all") & (metrics.cls == "astro")].iloc[0]
        self.assertAlmostEqual(astro.predicted_share, 0.10)
        self.assertAlmostEqual(astro.precision, 0.5)
        self.assertAlmostEqual(astro.true_share, 0.05)
        markers = pd.read_csv(os.path.join(res, "marker_metrics.csv"))
        sox9 = markers[(markers.scope == "all") & (markers.marker == "Sox9") & (markers.subset == "all")].iloc[0]
        self.assertAlmostEqual(sox9.ppv, 0.5)
        self.assertAlmostEqual(sox9.sensitivity, 1.0)
        consistency = pd.read_csv(os.path.join(res, "consistency.csv"))
        self.assertEqual(len(consistency), 2)
        self.assertTrue((consistency["class"] == 1).all())
        for name in ("confusion_all.png", "confusion_A.csv", "confusion_A1.csv", "summary.json"):
            self.assertTrue(os.path.isfile(os.path.join(res, name)), name)


if __name__ == "__main__":
    unittest.main()

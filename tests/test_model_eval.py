import csv
import gzip
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.core.yolo_slice import yolo_settings, yolo_slice_candidates
from src.validation.common import find_sessions, session_progress, write_json, write_rows
from src.validation.model_eval import DETECT_COLUMNS, block_plan, main as model_eval_main

DP = {"xsize": 512, "ysize": 512, "step": 384, "tILESIZE": 2048,
      "yolo": {"norm_low": 0.1, "norm_high": 99.9, "conf_thresh": 0.15, "nms_iou": 0.3}}


class _Array:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self):
        self.xyxy, self.conf, self.cls = _Array([[10, 10, 30, 30]]), _Array([0.5]), _Array([1])

    def __len__(self):
        return 1


class _Result:
    def __init__(self):
        self.boxes = _Boxes()


class FakeYolo:
    """One box at (10, 10, 30, 30) in every patch; records the conf it was called with."""

    def __init__(self):
        self.confs = []

    def predict(self, patches, device, verbose, conf, iou):
        self.confs.append(conf)
        return [_Result() for _ in patches]


class YoloSliceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.image = rng.integers(100, 2000, size=(2048, 2048)).astype(np.uint16)

    def test_full_patch_grid_and_offsets(self):
        model = FakeYolo()
        det = yolo_slice_candidates(model, self.image, yolo_settings(DP), "cpu")
        self.assertEqual(len(det), 25)            # 5 x 5 full patches on a 2048 tile
        self.assertEqual(sorted(set(det[:, 6])), [0, 384, 768, 1152, 1536])
        np.testing.assert_allclose(det[:, 0] - det[:, 6], 10)
        self.assertEqual(model.confs[0], 0.15)

    def test_region_runs_overlapping_patches_only(self):
        model = FakeYolo()
        det = yolo_slice_candidates(model, self.image, yolo_settings(DP), "cpu", conf=0.05,
                                    region=(800, 800, 1120, 1120))
        # x / y patches overlapping 800-1120: 384 (to 896), 768 (to 1280)
        self.assertEqual(sorted(map(tuple, det[:, 6:8].tolist())),
                         [(384, 384), (384, 768), (768, 384), (768, 768)])
        self.assertEqual(set(model.confs), {0.05})

    def test_blank_patch_skipped(self):
        image = self.image.copy()
        image[:, 900:] = 0                  # patches starting at x 1152 and 1536 are empty
        det = yolo_slice_candidates(FakeYolo(), image, yolo_settings(DP), "cpu")
        self.assertEqual(sorted(set(det[:, 6])), [0, 384, 768])
        self.assertEqual(len(det), 15)


class SessionListTest(unittest.TestCase):
    def test_find_sessions_and_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, elsewhere = os.path.join(tmp, "root"), os.path.join(tmp, "pilot")
            for path, sample in ((os.path.join(root, "B"), "S_B"), (os.path.join(root, "A"), "S_A"),
                                 (elsewhere, "S_P")):
                os.makedirs(os.path.join(path, "blocks"))
                blocks = [dict(block_id=f"{ch}_{k}", channel=ch) for ch in ("GFP", "RFP") for k in (1, 2)]
                write_json(os.path.join(path, "session.json"), dict(sample=sample, blocks=blocks))
            os.makedirs(os.path.join(root, "not_a_session"))
            with open(os.path.join(root, "sessions.txt"), "w", encoding="utf-8") as f:
                f.write("# kept where it was made\n../pilot\n")
            found = find_sessions([root])
            self.assertEqual([os.path.basename(p) for p in found], ["A", "B", "pilot"])
            self.assertEqual(find_sessions([root, elsewhere]), found)   # no duplicate

            block = os.path.join(elsewhere, "blocks", "GFP_1")
            os.makedirs(block)
            write_json(os.path.join(block, "review.json"), dict(status="reviewed", updated="2027-01-01T10:00:00"))
            write_rows(os.path.join(block, "gt_cells.csv"), ["cell_id"], [{"cell_id": "a"}, {"cell_id": "b"}])
            other = os.path.join(elsewhere, "blocks", "RFP_2")
            os.makedirs(other)
            write_json(os.path.join(other, "review.json"), dict(status="skipped", updated="2027-01-02T09:00:00"))
            progress = session_progress(elsewhere)
            self.assertEqual(progress["status"], dict(reviewed=1, in_progress=0, skipped=1, todo=2))
            self.assertEqual(progress["channels"]["GFP"]["reviewed"], 1)
            self.assertEqual(progress["n_cells_reviewed"], 2)
            self.assertEqual(progress["last_edit"], "2027-01-02T09:00:00")


class CellIdTest(unittest.TestCase):
    def test_next_id_above_ids_in_use(self):
        from src.validation.common import next_cell_number, unique_cell_ids
        # 3 boxes left after deleting some: a3 is taken, so the next one is not a4 = len + 1
        cells = [{"cell_id": "a1"}, {"cell_id": "a5"}, {"cell_id": "p0"}]
        self.assertEqual(next_cell_number(cells), 6)
        self.assertEqual(next_cell_number([]), 1)
        cells = [{"cell_id": "a77"}, {"cell_id": "a2"}, {"cell_id": "a77"}]
        self.assertTrue(unique_cell_ids(cells))
        self.assertEqual([c["cell_id"] for c in cells], ["a77", "a2", "a78"])
        self.assertFalse(unique_cell_ids(cells))


def cand(exposure, z, x1, y1, x2, y2, score, label, px, py):
    return dict(exposure=exposure, z=z, x1=x1, y1=y1, x2=x2, y2=y2, score=score, label=label,
                patch_x=px, patch_y=py, mean=500.0)


class ModelEvalEndToEndTest(unittest.TestCase):
    """One GFP (two-exposure) block, three cells, one model; score step only."""

    def test_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = os.path.join(tmp, "sessions", "S")
            out = os.path.join(tmp, "eval")
            config_path = os.path.join(tmp, "config.json")
            write_json(config_path, {
                "channels_routing": [{"id": "GFP", "type": "soma", "model": "yolo", "dir_key": "gfp_dir",
                                      "double_exposure": True, "second_intensity_id": "GFP2",
                                      "second_intensity_dir_key": "gfp_dir2", "fusion_iou_thresh": 0.3}],
                "paths": {"gfp_dir": tmp, "gfp_dir2": tmp}, "detection_params": DP,
                "model_classes": {"yolo": {"0": "neuron", "1": "glia"}}, "z_linker": {}})
            block_id = "GFP_01_t_z13"
            folder = os.path.join(session, "blocks", block_id)
            os.makedirs(folder)
            write_json(os.path.join(session, "session.json"), dict(
                sample="S", config=config_path, tile_shape=[40, 2048, 2048],
                channels={"GFP": {"strata": {"all": {"n_candidates": 100, "n_sampled": 1}}}},
                blocks=[dict(block_id=block_id, channel="GFP", stratum="all", inclusion_prob=0.01)]))
            meta = dict(block_id=block_id, sample="S", channel="GFP", tile="t",
                        origin=dict(x=800, y=800, z=10), shape=[18, 320, 320],
                        inner=dict(x0=32, x1=288, y0=32, y1=288, z0=3, z1=15), stratum="all",
                        inclusion_prob=0.01, slice_files=[f"s{i}.tif" for i in range(18)])
            write_json(os.path.join(folder, "block.json"), meta)
            write_json(os.path.join(folder, "review.json"), dict(status="reviewed", mode="blind"))
            gt = [dict(cell_id="A", **{"class": "neuron"}, x1=200, y1=200, x2=220, y2=220, z=3),
                  dict(cell_id="B", **{"class": "neuron"}, x1=150, y1=250, x2=170, y2=270, z=3),
                  dict(cell_id="C", **{"class": "glia"}, x1=80, y1=100, x2=110, y2=125, z=3)]
            for row in gt:
                row.update(origin="added", source_track_id="", uncertain=False)
            write_rows(os.path.join(folder, "gt_cells.csv"),
                       ["cell_id", "class", "x1", "y1", "x2", "y2", "z", "origin", "source_track_id",
                        "uncertain"], gt)
            write_rows(os.path.join(folder, "pred_tracks.csv"),
                       ["track_id", "class", "x1", "y1", "x2", "y2", "z", "z_min", "z_max", "n_members"], [])

            rows = []
            for exposure in (0, 1):
                for z in (12, 13, 14):
                    rows.append(cand(exposure, z, 1000, 1000, 1020, 1020, 0.5, 0, 768, 768))   # A
                    rows.append(cand(exposure, z, 950, 1050, 970, 1070, 0.12, 0, 768, 768))    # B (low score)
                    # C at the x seam 896: patch 384 sees the left part (cut, glia),
                    # patch 768 the whole cell (neuron)
                    rows.append(cand(exposure, z, 880, 900, 896, 925, 0.9, 1, 384, 768))
                    rows.append(cand(exposure, z, 880, 900, 910, 925, 0.6, 0, 768, 768))
                    rows.append(cand(exposure, z, 300, 300, 320, 320, 0.9, 0, 0, 0))           # outside crop
            det_dir = os.path.join(out, "detect", "S", block_id)
            os.makedirs(det_dir)
            pd.DataFrame(rows, columns=DETECT_COLUMNS).to_csv(
                os.path.join(det_dir, "m1.csv.gz"), index=False, compression="gzip")
            plan = block_plan(meta, 40, 7, 64)
            write_json(os.path.join(det_dir, "plan.json"), dict(plan, tile="t", n_exposures=2))
            write_json(os.path.join(out, "detect", "manifest.json"), dict(
                settings=dict(conf=0.05, z_pad=7, margin=64),
                models={"m1": dict(path="m1.pt", sha256="x")}, capped_patches={}))

            model_eval_main(["score", os.path.join(tmp, "sessions"), "--out", out,
                             "--thresholds", "0.1", "0.15", "--bootstrap", "20", "--workers", "1"])

            metrics = pd.read_csv(os.path.join(out, "metrics.csv"))
            pooled = metrics[(metrics.estimate == "pooled") & (metrics.scope == "GFP")].set_index("variant")
            self.assertEqual(pooled.loc["pipeline", ["tp", "fp", "fn"]].tolist(), [0, 0, 3])
            # rule off: C keeps two boxes (glia half, neuron full; NMS is per class) -> 2 tracks
            self.assertEqual(pooled.loc["m1|cut_off|0.15", ["tp", "fp", "fn"]].tolist(), [2, 1, 1])
            self.assertEqual(pooled.loc["m1|cut_off|0.1", ["tp", "fp", "fn"]].tolist(), [3, 1, 0])
            self.assertEqual(pooled.loc["m1|cut_on|0.15", ["tp", "fp", "fn"]].tolist(), [2, 0, 1])
            self.assertEqual(pooled.loc["m1|cut_on|0.1", ["tp", "fp", "fn"]].tolist(), [3, 0, 0])

            cut = pd.read_csv(os.path.join(out, "cut_boxes.csv")).set_index("variant")
            # 3 layers x 2 exposures: the half box of C dropped, its full box made glia
            self.assertEqual(int(cut.loc["m1|cut_on|0.15", "cut_dropped"]), 6)
            self.assertEqual(int(cut.loc["m1|cut_on|0.15", "glia_relabel"]), 6)
            self.assertEqual(int(cut.loc["m1|cut_off|0.15", "cut_dropped"]), 0)

            outcomes = pd.read_csv(os.path.join(out, "outcomes.csv"))
            c_off = outcomes[(outcomes.variant == "m1|cut_off|0.15") & (outcomes.gt_id == "C")].iloc[0]
            c_on = outcomes[(outcomes.variant == "m1|cut_on|0.15") & (outcomes.gt_id == "C")].iloc[0]
            self.assertEqual(c_off.pred_class, "neuron")   # matched the full (neuron) box
            self.assertEqual(c_on.pred_class, "glia")      # full box, glia by priority
            self.assertTrue(bool(c_on.patch_overlap))      # x 895 lies in patches 384 and 768
            a_row = outcomes[(outcomes.variant == "m1|cut_off|0.15") & (outcomes.gt_id == "A")].iloc[0]
            self.assertFalse(bool(a_row.patch_overlap))

            paired = pd.read_csv(os.path.join(out, "paired_vs_reference.csv"))
            row = paired[(paired.variant == "m1|cut_off|0.1") & (paired.scope == "GFP")].iloc[0]
            self.assertAlmostEqual(row.d_recall, 1 - 2 / 3)
            self.assertTrue(os.path.isfile(os.path.join(out, "pr_curves.png")))


if __name__ == "__main__":
    unittest.main()

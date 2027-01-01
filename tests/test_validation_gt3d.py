import csv
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.validation import common
from src.validation.common import confusion, gt_from_predictions, metrics_from_confusion, score_block
from src.validation.confusion import main as confusion_main
from src.validation.confusion import stratum_weights
from src.validation.sample_blocks import StackIndex, block_grid, count_in_blocks, pps_systematic, tile_weights

INNER = dict(x0=10, x1=110, y0=10, y1=110, z0=2, z1=8)


def track(track_id, cls, x, y, z, z_min=None, z_max=None, size=20):
    return {"track_id": track_id, "class": cls, "x1": x - size / 2, "y1": y - size / 2,
            "x2": x + size / 2, "y2": y + size / 2, "z": z,
            "z_min": z if z_min is None else z_min, "z_max": z if z_max is None else z_max, "n_members": 1}


def cell(cell_id, cls, x, y, z, origin="added", source="", uncertain=False, size=20):
    return {"cell_id": cell_id, "class": cls, "x1": x - size / 2, "y1": y - size / 2,
            "x2": x + size / 2, "y2": y + size / 2, "z": z, "origin": origin,
            "source_track_id": source, "uncertain": uncertain}


def outcome_counts(rows):
    return sorted((r["gt_class"], r["pred_class"]) for r in rows)


class EditModeTest(unittest.TestCase):
    def test_edits_define_outcomes(self):
        tracks = [track("t1", "neuron", 50, 50, 4), track("t2", "glia", 80, 80, 5),
                  track("t3", "neuron", 30, 30, 3), track("t4", "glia", 60, 30, 6)]
        gt = gt_from_predictions(tracks)
        del gt[2]                                     # t3 deleted -> FP
        gt[1]["class"] = "neuron"                     # t2 relabelled: GT neuron, predicted glia
        gt[2]["x1"] += 30                             # t4 moved far: still the same track (edit mode)
        gt[2]["x2"] += 30
        gt.append(cell("a1", "glia", 90, 40, 4))      # missed cell -> FN
        rows = score_block(gt, tracks, INNER, "edit")
        self.assertEqual(outcome_counts(rows), sorted([
            ("neuron", "neuron"), ("neuron", "glia"), ("none", "neuron"), ("glia", "glia"), ("glia", "none")]))

    def test_scoring_box_and_uncertain(self):
        tracks = [track("in", "neuron", 50, 50, 4), track("out_xy", "neuron", 5, 50, 4),
                  track("out_z", "neuron", 50, 50, 9), track("unsure", "glia", 70, 70, 4)]
        gt = gt_from_predictions(tracks)
        gt[3]["uncertain"] = True
        gt.append(cell("a1", "neuron", 120, 50, 4))   # drawn outside the box: not a miss
        gt.append(cell("a2", "glia", 40, 90, 5, uncertain=True))
        rows = score_block(gt, tracks, INNER, "edit")
        self.assertEqual(outcome_counts(rows), [("neuron", "neuron")])

    def test_two_cells_on_one_track_rejected(self):
        tracks = [track("t1", "neuron", 50, 50, 4)]
        gt = gt_from_predictions(tracks) * 2
        with self.assertRaises(ValueError):
            score_block(gt, tracks, INNER, "edit")


class BlindModeTest(unittest.TestCase):
    def test_geometric_matching(self):
        tracks = [track("t1", "neuron", 50, 50, 4, 3, 6), track("t2", "glia", 80, 80, 5),
                  track("t3", "neuron", 30, 30, 3)]
        gt = [cell("b1", "neuron", 53, 48, 6),       # within t1's z range, 3.6 px away
              cell("b2", "neuron", 80, 80, 7),       # t2 at z 5: gap 2 > z_tol -> no match
              cell("b3", "glia", 31, 31, 4)]         # t3, gap 1 -> match, class differs
        rows = score_block(gt, tracks, INNER, "blind")
        self.assertEqual(outcome_counts(rows), sorted([
            ("neuron", "neuron"), ("neuron", "none"), ("none", "glia"), ("glia", "neuron")]))

    def test_member_box_matching(self):
        t = track("t1", "glia", 50, 50, 4, 2, 6)
        t["members"] = [(2, 40, 40, 60, 60), (4, 70, 70, 90, 90), (6, 40, 40, 60, 60)]
        gt_far = [cell("b1", "glia", 50, 50, 4)]             # middle box is elsewhere on layer 4
        self.assertEqual(outcome_counts(score_block(gt_far, [t], INNER, "blind")),
                         [("glia", "none"), ("none", "glia")])
        gt_near = [cell("b1", "glia", 80, 80, 4)]
        self.assertEqual(outcome_counts(score_block(gt_near, [t], INNER, "blind")), [("glia", "glia")])
        big = [cell("b1", "glia", 75, 75, 4, size=60)]       # big tuft box holds the track's centre
        t["members"] = [(4, 85, 85, 95, 95)]
        self.assertEqual(outcome_counts(score_block(big, [t], INNER, "blind")), [("glia", "glia")])

    def test_unmatched_track_at_z_edge_not_counted(self):
        """center rule only: edge tracks are not false detections."""
        edge = track("t1", "neuron", 50, 50, 2, 0, 4)        # runs out of the box below, middle on z0
        deep = track("t2", "neuron", 80, 80, 3, 0, 4)        # middle 1 layer in: z_tol 1 -> edge too
        inner = track("t3", "neuron", 30, 30, 2, 2, 3)       # starts at z0 but does not leave the box
        rows = score_block([], [edge, deep, inner], INNER, "blind", z_rule="center")
        self.assertEqual([r["track_id"] for r in rows], ["t3"])
        self.assertEqual(len(score_block([], [edge, deep, inner], INNER, "edit", z_rule="center")), 3)
        # exposed rule: every track with a layer in the depth counts
        rows = score_block([], [edge, deep, inner], INNER, "blind")
        self.assertEqual(sorted(r["track_id"] for r in rows), ["t1", "t2", "t3"])

    def test_exposed_rule(self):
        """A cell centred outside the depth but showing in it is scored under "exposed"."""
        out_mid = track("t1", "neuron", 50, 50, 0, 0, 2)     # middle layer 0 (outside), reaches z0 = 2
        out_all = track("t2", "neuron", 80, 80, 0, 0, 1)     # never in the depth
        out_xy = track("t3", "neuron", 5, 50, 4, 3, 5)       # in depth, centre outside in x
        gt = [cell("a1", "neuron", 50, 50, 2)]               # boxed on the boundary layer
        rows = score_block(gt, [out_mid, out_all, out_xy], INNER, "blind")
        self.assertEqual([(r["gt_id"], r["track_id"]) for r in rows], [("a1", "t1")])
        # missed by the pipeline: a miss under both rules (the GT box is on a layer in the depth)
        self.assertEqual(outcome_counts(score_block(gt, [], INNER, "blind")), [("neuron", "none")])
        # an unmatched exposed track is a false detection under "exposed" only
        self.assertEqual(outcome_counts(score_block([], [out_mid], INNER, "blind")), [("none", "neuron")])
        self.assertEqual(score_block([], [out_mid], INNER, "blind", z_rule="center"), [])
        # GT boxed on an outside layer, its track reaching into the depth: counted under "exposed"
        gt_out = [cell("a2", "glia", 50, 50, 1)]
        self.assertEqual(outcome_counts(score_block(gt_out, [out_mid], INNER, "blind")), [("glia", "neuron")])
        self.assertEqual(score_block(gt_out, [out_mid], INNER, "blind", z_rule="center"), [])
        # per-layer boxes decide when present: a gap over the depth is not "showing"
        gap = dict(out_mid, members=[(0, 40, 40, 60, 60), (8, 40, 40, 60, 60)], z_max=8)
        self.assertEqual(score_block([], [gap], INNER, "blind"), [])
        with self.assertRaises(ValueError):
            score_block([], [], INNER, "blind", z_rule="middle")

    def test_one_to_one(self):
        tracks = [track("t1", "neuron", 50, 50, 4), track("t2", "neuron", 54, 50, 4)]
        gt = [cell("b1", "neuron", 52, 50, 4)]
        rows = score_block(gt, tracks, INNER, "blind")
        self.assertEqual(outcome_counts(rows), [("neuron", "neuron"), ("none", "neuron")])


class MetricsTest(unittest.TestCase):
    def test_metrics(self):
        mat = np.array([[8, 2, 1], [1, 4, 2], [3, 1, 0]])
        m = metrics_from_confusion(mat)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (15, 4, 3))
        self.assertAlmostEqual(m["precision"], 15 / 19)
        self.assertAlmostEqual(m["recall"], 15 / 18)
        self.assertAlmostEqual(m["class_accuracy_matched"], 12 / 15)
        self.assertAlmostEqual(m["neuron_precision"], 8 / 12)
        self.assertAlmostEqual(m["glia_recall"], 4 / 7)

    def test_confusion_layout(self):
        rows = [dict(gt_class="glia", pred_class="none"), dict(gt_class="none", pred_class="neuron")]
        mat = confusion(rows)
        self.assertEqual(mat[1, 2], 1)
        self.assertEqual(mat[2, 0], 1)


class WeightTest(unittest.TestCase):
    def test_inclusion_weights(self):
        blocks = [dict(block_id=f"b{i}", sample="S", key=("S", "RFP", "region"), n_candidates=100,
                       n_sampled=4, inclusion_prob=p) for i, p in enumerate([0.1, 0.05, 0.2])]
        w = stratum_weights(blocks)       # 3 of 4 sampled blocks reviewed
        self.assertAlmostEqual(w["b0|S"], (4 / 3) / 0.1)
        self.assertAlmostEqual(w["b1|S"], (4 / 3) / 0.05)


class SamplingTest(unittest.TestCase):
    params = dict(block_xy=100, block_z=10, core_safety_px=10)

    def test_grid_stays_in_core(self):
        grid = block_grid((60, 1000, 1000), (150, 150), self.params)
        self.assertGreaterEqual(min(grid["x"]), 160)
        self.assertLessEqual(max(grid["x"]) + 100, 840)
        self.assertEqual(grid["z"], [0, 10, 20, 30, 40, 50])

    def test_counts(self):
        grid = {"x": [100, 200], "y": [100, 200], "z": [0, 10]}
        counts = count_in_blocks([150, 250, 50, 150], [150, 150, 150, 250], [5, 15, 5, 5], grid, self.params)
        self.assertEqual(dict(counts), {(0, 100, 100): 1, (10, 100, 200): 1, (0, 200, 100): 1})

    def test_z_margin(self):
        grid = block_grid((200, 1000, 1000), (150, 150), dict(self.params, z_margin=50))
        self.assertEqual(grid["z"][0], 50)
        self.assertLessEqual(grid["z"][-1] + 10, 150)

    def test_pps_inclusion_probabilities(self):
        w = np.array([1.0] * 20 + [4.0] * 5 + [100.0])
        chosen, pi = pps_systematic(w, 6, np.random.default_rng(0))
        self.assertEqual(len(chosen), 6)
        self.assertEqual(len(set(chosen.tolist())), 6)
        self.assertEqual(pi[-1], 1.0)                       # heavy block taken for sure
        self.assertAlmostEqual(pi.sum(), 6)
        self.assertAlmostEqual(pi[20] / pi[0], 4)
        counts = np.zeros(len(w))
        for seed in range(4000):
            counts[pps_systematic(w, 6, np.random.default_rng(seed))[0]] += 1
        np.testing.assert_allclose(counts / 4000, pi, atol=0.03)
        self.assertEqual(len(pps_systematic(w, 0, np.random.default_rng(0))[0]), 0)
        self.assertEqual(len(pps_systematic(w[:3], 5, np.random.default_rng(0))[0]), 3)

    def test_tile_weights_floor(self):
        c = ([dict(tile="a", n_tracks=8)] * 2 + [dict(tile="b", n_tracks=2)] * 2
             + [dict(tile="c", n_tracks=0)] * 2)
        w = tile_weights(c, 0.5)
        self.assertAlmostEqual(w["a"]["weight"], 8 ** 0.5)
        self.assertAlmostEqual(w["c"]["weight"], (0.25 * 5) ** 0.5)   # floor: quarter of median 5
        self.assertEqual(tile_weights(c, 0.0)["c"]["weight"], 1.0)

    def test_slice_index_by_name_and_raw_z(self):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "row", "tileA")
            os.makedirs(folder)
            for name in ("s_100.tiff", "s_180.tiff", "s_260.tiff"):
                open(os.path.join(folder, name), "wb").close()
            stacks = StackIndex(root)
            index = stacks.slice_index("tileA", pd.Series(["/x/tileA/s_260.tiff", "/elsewhere/other.tiff"]),
                                       pd.Series([3, 2]))
            self.assertEqual(index.tolist(), [2, 1])


class EndToEndTest(unittest.TestCase):
    def test_confusion_cli(self):
        with tempfile.TemporaryDirectory() as root:
            session = os.path.join(root, "s1")
            blocks = []
            for name, status in (("RFP_01", "reviewed"), ("RFP_02", "in_progress")):
                folder = os.path.join(session, "blocks", name)
                os.makedirs(folder)
                tracks = [track("t1", "neuron", 50, 50, 4), track("t2", "glia", 80, 80, 5)]
                common.write_rows(os.path.join(folder, "pred_tracks.csv"), common.TRACK_COLUMNS, tracks)
                gt = gt_from_predictions(tracks)[:1] + [cell("a1", "neuron", 30, 80, 3)]
                common.save_gt(session, name, gt)
                common.save_review(session, name, {"status": status, "mode": "edit"})
                common.write_json(os.path.join(folder, "block.json"), dict(
                    block_id=name, channel="RFP", tile="T", origin=dict(x=100, y=200, z=10),
                    inner=INNER, stratum="cells", slice_files=[f"z{i}.tiff" for i in range(12)]))
                blocks.append(dict(block_id=name, channel="RFP", stratum="cells"))
            common.write_json(os.path.join(session, "session.json"), dict(
                sample="S1", blocks=blocks,
                channels={"RFP": {"strata": {"cells": {"n_candidates": 40, "n_sampled": 2}}}}))
            out = os.path.join(root, "eval")
            confusion_main([session, "--out", out, "--bootstrap", "50"])
            with open(os.path.join(out, "metrics.csv"), newline="") as handle:
                metrics = {r["estimate"]: r for r in csv.DictReader(handle)}
            self.assertEqual(float(metrics["pooled"]["tp"]), 1)
            self.assertEqual(float(metrics["pooled"]["fp"]), 1)
            self.assertEqual(float(metrics["pooled"]["fn"]), 1)
            self.assertEqual(float(metrics["weighted"]["tp"]), 40)
            gt = pd.read_csv(os.path.join(out, "ground_truth_3d.csv"))
            self.assertEqual(gt.loc[gt.cell_id == "a1", "tile_x1"].item(), 120)
            self.assertEqual(gt.loc[gt.cell_id == "a1", "slice_file"].item(), "z3.tiff")
            with open(os.path.join(out, "summary.json")) as handle:
                self.assertEqual(len(json.load(handle)["skipped_blocks"]), 1)
            self.assertTrue(os.path.isfile(os.path.join(out, "confusion_RFP.png")))
            compare = pd.read_csv(os.path.join(out, "z_rule_comparison.csv"))
            self.assertEqual(sorted(compare.z_rule), ["center", "exposed"])
            self.assertEqual(compare.loc[compare.used, "z_rule"].item(), "exposed")
            # skipped: never scored
            common.save_review(session, "RFP_02", {"status": "skipped", "mode": "edit",
                                                   "skip_reason": "poor image quality"})
            confusion_main([session, "--out", out, "--bootstrap", "50", "--include-unreviewed"])
            with open(os.path.join(out, "metrics.csv"), newline="") as handle:
                metrics = {r["estimate"]: r for r in csv.DictReader(handle)}
            self.assertEqual(float(metrics["pooled"]["tp"]), 1)
            with open(os.path.join(out, "summary.json")) as handle:
                self.assertIn("poor image quality", json.load(handle)["skipped_blocks"][0])


if __name__ == "__main__":
    unittest.main()

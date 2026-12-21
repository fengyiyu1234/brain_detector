import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.training import mine_candidates as mc

MEMBER_COLS = mc.MEMBER_COLS


def member(track, det, z, box, cls, tile="t1", score=0.5, mean=100.0):
    return dict(track_id=track, detection_id=det, tile_name=tile, slice_name=f"{tile}_{z}", z=z,
                x1=box[0], y1=box[1], x2=box[2], y2=box[3], score=score, mean=mean, **{"class": cls})


def write_result(root):
    d6 = os.path.join(root, "6_3d_global")
    d7 = os.path.join(root, "7_colocalization")
    os.makedirs(d6)
    os.makedirs(os.path.join(d7, "cell_centroids"))
    big, small = (0, 0, 40, 40), (10, 10, 22, 22)
    rows = [
        # A: neuron, neuron, glia -> glia (glia_minority)
        member("A", "a1", 1, big, "neuron_RFP"), member("A", "a2", 2, big, "neuron_RFP"),
        member("A", "a3", 3, big, "glia_RFP"),
        # B: z5 kept box relabelled glia by cross-tile dedup -> own votes all neuron
        member("B", "b1", 5, (100, 0, 140, 40), "glia_RFP"),
        member("B", "b2", 6, (100, 0, 140, 40), "neuron_RFP"),
        # D: second layer only inside the first (IoU < 0.35, IoMin 1)
        member("D", "d1", 1, (200, 0, 240, 40), "neuron_RFP"),
        member("D", "d2", 2, (210, 10, 222, 22), "neuron_RFP"),
        # E: one layer
        member("E", "e1", 4, (300, 0, 340, 40), "neuron_RFP", score=0.16),
    ]
    # C: 7 layers
    rows += [member("C", f"c{z}", z, (400, 0, 440, 40), "neuron_RFP") for z in range(1, 8)]
    m = pd.DataFrame(rows)[MEMBER_COLS]
    m.to_csv(os.path.join(d6, "RFP_track_members.csv"), index=False)
    best = {"A": "a2", "B": "b1", "C": "c4", "D": "d1", "E": "e1"}
    cls = {"A": "glia_RFP", "B": "glia_RFP", "C": "neuron_RFP", "D": "neuron_RFP", "E": "neuron_RFP"}
    tracks = []
    for tid, g in m.groupby("track_id"):
        tracks.append(dict(track_id=tid, best_detection_id=best[tid], best_box_z=int(g.z.median()),
                           z_min=g.z.min(), z_max=g.z.max(), member_count=len(g), **{"class": cls[tid]}))
    pd.DataFrame(tracks).to_csv(os.path.join(d6, "RFP_3d_tracked.csv"), index=False)
    pd.DataFrame([dict(detection_id="x9", tile_name="t2", z=5, score=0.3, x1=100, y1=0, x2=140, y2=40,
                       kept_detection_id="b1", kept_tile="t1", kept_score=0.5, iou=0.9, iomin=0.9,
                       kept_relabelled_glia=True, **{"class": "glia_RFP"})]).to_csv(
        os.path.join(d6, "RFP_link_dedup.csv"), index=False)
    pd.DataFrame(columns=["track_id", "channel", "decision", "reason", "member_count", "threshold",
                          "member_detection_ids"]).to_csv(
        os.path.join(d6, "RFP_track_rejections.csv"), index=False)
    pd.DataFrame([dict(coloc_id="cA", channel="RFP", track_id="A"),
                  dict(coloc_id="cC", channel="RFP", track_id="C"),
                  dict(coloc_id="cC", channel="Sox9", track_id="S1")]).to_csv(
        os.path.join(d7, "coloc_source_3d.csv"), index=False)
    pd.DataFrame([{"coloc_id": "cA"}]).to_csv(os.path.join(d7, "cell_centroids", "ob_glia_RFP.csv"), index=False)
    pd.DataFrame([{"coloc_id": "cC"}]).to_csv(os.path.join(d7, "cell_centroids", "ob_neuron_RFP_Sox9.csv"), index=False)
    pd.DataFrame([dict(stage="channel_cross_class_suppression", channel="RFP", track_id="N1",
                       other_track_id="A", decision="rejected_neuron", reason="inside_glia",
                       metric=0.9, threshold=0.8)]).to_csv(os.path.join(d7, "coloc_decisions.csv"), index=False)


class MineCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.result = os.path.join(self.tmp, "res")
        write_result(self.result)
        self.cfg = os.path.join(self.tmp, "config_S1.json")
        with open(self.cfg, "w") as f:
            json.dump({"channels_routing": [
                {"id": "RFP", "type": "soma", "model": "yolo", "active": True},
                {"id": "Sox9", "type": "tf", "model": "stardist", "active": True}],
                "paths": {"pATHRESULT": self.result}}, f)

    def test_flags_and_summary(self):
        out = os.path.join(self.tmp, "out")
        self.assertEqual(mc.main(["--config", self.cfg, "--out", out, "--quota", "5"]), 0)
        tr = pd.read_csv(os.path.join(out, "tracks", "S1_RFP.csv.gz")).set_index("track_id")
        self.assertTrue(tr.loc["A", "f_glia_minority"])
        self.assertFalse(tr.loc["A", "f_mixed_class"])
        self.assertTrue(tr.loc["A", "f_dn_glia"])
        self.assertTrue(tr.loc["A", "f_glia_ate_neuron"])
        self.assertEqual(tr.loc["B", "n_glia_layers"], 0)
        self.assertEqual(tr.loc["B", "n_neuron_layers"], 2)
        self.assertTrue(tr.loc["B", "f_tile_conflict"])
        self.assertTrue(tr.loc["C", "f_z_span_max"])
        self.assertTrue(tr.loc["C", "f_neuron_tf_pos"])
        self.assertTrue(tr.loc["D", "f_iomin_link"])
        self.assertTrue(tr.loc["D", "f_short"] and tr.loc["E", "f_short"])
        self.assertFalse(tr.loc["C", "f_short"] or tr.loc["C", "f_iomin_link"])
        self.assertTrue(tr["f_tile_edge"].eq(False).all())     # no frame XML
        s = pd.read_csv(os.path.join(out, "summary.csv")).iloc[0]
        self.assertEqual(s["glia"], 2)
        self.assertEqual(s["glia_minority"], 2)
        self.assertEqual(s["glia_only_by_relabel"], 1)
        self.assertEqual(s["glia_flip_if_majority"], 2)
        cands = pd.read_csv(os.path.join(out, "candidates.csv"))
        self.assertEqual(cands["track_id"].nunique(), len(cands))
        self.assertTrue(set(cands["track_id"]) <= set("ABCDE"))

    def test_sampling_caps_and_one_per_cell(self):
        n = 60
        frame = pd.DataFrame({
            "sample": "S", "channel": np.where(np.arange(n) % 2, "GFP", "RFP"),
            "track_id": [f"t{i}" for i in range(n)],
            "coloc_id": [f"c{i // 2}" for i in range(n)],       # GFP and RFP track of one cell
            "tile_name": np.where(np.arange(n) < 40, "tileA", "tileB")})
        for s in mc.STRATA:
            frame[f"f_{s}"] = s == "low_score"
        out = mc.sample_candidates(frame, quota=20, random_frac=0.0, per_tile=15, per_tile_stratum=4,
                                   rng=np.random.default_rng(0), exclude_tiles={"tileB"})
        self.assertEqual(len(out), 4)                       # tileB excluded, 4 per tile and stratum
        self.assertEqual(out["coloc_id"].nunique(), 4)
        self.assertTrue((out["stratum"] == "low_score").all())
        self.assertTrue((out["stratum_population"] == 40).all())
        out = mc.sample_candidates(frame, quota=20, random_frac=0.5, per_tile=15, per_tile_stratum=4,
                                   rng=np.random.default_rng(0))
        # random share of min(population 60, quota 20) signal picks, drawn first
        self.assertEqual((out["stratum"] == "random").sum(), 20)
        self.assertEqual(out["coloc_id"].nunique(), len(out))

    def test_parse_exclude(self):
        self.assertEqual(mc.parse_exclude(["TSC8=a,b", "TSC8=c", "TSC10=d"]),
                         {"TSC8": {"a", "b", "c"}, "TSC10": {"d"}})


if __name__ == "__main__":
    unittest.main()

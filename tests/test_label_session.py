import os
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
import tifffile

from src.training import attach_16bit
from src.training.export_labels import export, patches_for, visible
from src.training.label_editor import Editor, line_segments
from src.training.label_session import (
    GLIA, ITEM_COLS, NEURON, find_tufts, flag_crowded, label_path, load_items, make_box,
    pre_path, read_image, smooth, tuft_box, write_image, write_json)
from src.training.prep_hardmine import GLIA_STRATA, crop_boxes, place, select
from src.training.prep_old_labels import KINDS, VIEW, auto_boxes, check_against_model, true_centre


def scene(size=400, tufts=(), edge=False):
    image = np.full((size, size), 40, np.uint8)
    if edge:
        image[:, :size // 2] = 2
    for x, y, r in tufts:
        cv2.circle(image, (x, y), r, 120, -1)
        cv2.circle(image, (x, y), 6, 250, -1)
    noise = np.random.default_rng(0).normal(0, 2, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


class TuftTest(unittest.TestCase):
    def test_box_grows_to_the_whole_tuft(self):
        box, why = tuft_box(smooth(scene(tufts=[(200, 200, 30)])), 200, 200)
        self.assertEqual(why, "")
        self.assertAlmostEqual(box["x2"] - box["x1"], 64, delta=10)
        self.assertAlmostEqual((box["x1"] + box["x2"]) / 2, 200, delta=3)

    def test_no_tuft_is_flagged(self):
        self.assertEqual(tuft_box(smooth(scene()), 200, 200)[1], "no_signal")

    def test_touching_cells_are_split_and_heavy_overlap_flagged(self):
        s = smooth(scene(tufts=[(180, 200, 25), (225, 200, 25)]))
        a, _ = tuft_box(s, 180, 200, [(225, 200)])
        b, _ = tuft_box(s, 225, 200, [(180, 200)])
        self.assertLess(a["x2"], 210)
        self.assertGreater(b["x1"], 195)
        pair = [make_box(0, 0, 50, 50, GLIA), make_box(10, 10, 60, 60, GLIA), make_box(10, 10, 60, 60, NEURON)]
        flag_crowded(pair)
        self.assertEqual([p["flag"] for p in pair], ["crowded", "crowded", ""])

    def test_missed_tuft_found_but_not_tissue_edge_or_known_cell(self):
        s = smooth(scene(tufts=[(300, 200, 22)], edge=True))
        found = find_tufts(s, [])
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual((found[0]["x1"] + found[0]["x2"]) / 2, 300, delta=4)
        self.assertEqual(find_tufts(s, found), [])


class OldLabelTest(unittest.TestCase):
    def test_only_one_copy_per_view_and_channel(self):
        base = "T6_F_P30_Ctrl1_TamE15_S1_01_#2-025_0GR_0500_1500"
        names = [base + s for s in ("_ch1", "_ch2", "_s_ch1", "_GR_ch1", "_GRs_ch2")]
        self.assertEqual([bool(VIEW.match(n)) for n in names], [True, True, False, False, False])
        rg0 = KINDS["RG0"]["view"]
        names = ["205000_254400_391600_RG0_0000_1024_ch1", "P30_NcreMADMEGFR++_3583M_10x_S1_RG0-1_0000_0000_ch2",
                 "205000_254400_391600_RG0_0000_1024_GRs_ch1", "205000_254400_391600_RG0_0000_1024_s_ch2", base + "_ch1"]
        self.assertEqual([bool(rg0.match(n)) for n in names], [True, True, False, False, False])

    def test_boxes_scaled_and_border_boxes_recentred(self):
        self.assertEqual(true_centre(0, 100, 14, 120, 500, 500, 20), (4, 110))
        big = np.full((750, 750), 30, np.uint8)
        box, = auto_boxes(big, [(NEURON, 90, 190, 110, 210)], (500, 500), 1.5, 20)
        self.assertEqual((box["x1"] + box["x2"], box["y1"] + box["y2"]), (300, 600))
        self.assertAlmostEqual(box["x2"] - box["x1"], 39)

    def test_model_checks(self):
        boxes = [make_box(0, 0, 40, 40, NEURON)]
        dets = [make_box(1, 1, 41, 41, GLIA, score=0.8), make_box(200, 200, 240, 240, GLIA, score=0.3),
                make_box(300, 300, 340, 340, NEURON, score=0.3)]
        suspects = check_against_model(boxes, dets, 0.25, 0.4, 0.5)
        self.assertEqual([s["x1"] for s in suspects], [200])
        self.assertEqual(boxes[0]["flag"], "class?")


class EditorTest(unittest.TestCase):
    def test_confirm_delete_undo(self):
        e = Editor(scene(), [make_box(10, 10, 50, 50, GLIA, "small"), make_box(100, 100, 150, 150, GLIA, "missed?")])
        self.assertEqual((e.at(30, 30), e.at(120, 120), e.at(70, 70)), (0, 1, None))
        e.set_class(0, NEURON)
        self.assertEqual((e.boxes[0]["cls"], e.boxes[0]["flag"]), (NEURON, ""))
        e.delete(1)
        self.assertEqual(len(e.boxes), 1)
        e.undo()
        e.undo()
        self.assertEqual((e.boxes[0]["cls"], e.boxes[0]["flag"], len(e.boxes)), (GLIA, "small", 2))
        self.assertFalse(e.undo())

    def test_add_and_resize(self):
        e = Editor(scene(tufts=[(200, 200, 30)]), [])
        self.assertTrue(e.add_at(80, 80, NEURON))
        self.assertTrue(e.add_at(200, 200, GLIA))
        self.assertAlmostEqual(e.boxes[1]["x2"] - e.boxes[1]["x1"], 64, delta=10)
        self.assertEqual(e.grip_at(61, 61, 5), (0, "x1", "y1"))
        self.assertIsNone(e.grip_at(61, 80, 5))
        self.assertEqual(e.grip_at(61, 80, 5, selected=0), (0, "x1", ""))
        e.boxes.append(make_box(20, 79, 60, 110, GLIA))   # its corner touches the side of box 0
        self.assertEqual(e.grip_at(60, 80, 5, selected=0), (0, "x1", ""))
        self.assertEqual(e.grip_at(60, 80, 5), (2, "x2", "y1"))
        e.boxes.pop()
        e.replace(0, make_box(20, 60, 99, 99, GLIA))
        self.assertEqual((e.boxes[0]["x1"], e.boxes[0]["cls"]), (20, NEURON))
        self.assertFalse(e.add(make_box(5, 5, 7, 7, NEURON)))
        self.assertFalse(e.add_at(-5, 10, NEURON))

    def test_dashed_sides_reach_both_corners(self):
        box = make_box(0, 0, 60, 40, GLIA)
        self.assertEqual(len(line_segments(box, False)), 4)
        dashes = line_segments(box, True)
        self.assertGreater(len(dashes), 12)
        top = [(a[1], a[1] + v[1]) for a, v in dashes if a[0] == 0 and v[0] == 0]
        self.assertAlmostEqual(min(t[0] for t in top), 0)
        self.assertAlmostEqual(max(t[1] for t in top), 60)


class DuplicateChannelTest(unittest.TestCase):
    def test_share_and_choice(self):
        from src.training.drop_duplicate_channels import keep_first, same_share
        a = [make_box(10, 10, 50, 50, GLIA), make_box(100, 100, 140, 140, NEURON)]
        self.assertEqual(same_share(a, a), 1.0)
        self.assertAlmostEqual(same_share(a, a[:1]), 0.5)
        self.assertEqual(same_share([], []), 1.0)
        x = dict(answered=False, boxes=a, sharp=1.0)
        y = dict(answered=True, boxes=a[:1], sharp=0.5)
        self.assertIs(keep_first(x, y)[0], y)          # an answered image is kept
        y["answered"] = False
        self.assertIs(keep_first(y, x)[0], x)          # then the one with more boxes


class ExportTest(unittest.TestCase):
    def session(self, root, audit_done):
        for i, (queue, dtype) in enumerate([("review", np.uint16), ("audit", np.uint8), ("auto", np.uint8), ("review", np.uint8)]):
            key = f"i{i}"
            os.makedirs(os.path.join(root, "images"), exist_ok=True)
            ext = "tif" if dtype == np.uint16 else "png"
            write_image(os.path.join(root, "images", f"{key}.{ext}"), np.full((750, 750), 100, dtype))
            write_json(pre_path(root, key), dict(boxes=[make_box(10, 10, 50, 50, GLIA)], suspects=[]))
            self.rows.append(dict.fromkeys(ITEM_COLS, "") | dict(
                item_id=key, source="old_T", split="training", queue=queue, priority=0, image=f"images/{key}.{ext}",
                low=0, high=200 if dtype == np.uint16 else 255))
        pd.DataFrame(self.rows).to_csv(os.path.join(root, "items.csv"), index=False)
        write_json(label_path(root, "i0"), dict(status="edited", seconds=3, boxes=[make_box(700, 700, 740, 740, NEURON)]))
        write_json(label_path(root, "i3"), dict(status="unsure", seconds=3, boxes=[]))
        if audit_done:
            write_json(label_path(root, "i1"), dict(status="correct", seconds=1, boxes=[make_box(10, 10, 50, 50, GLIA)]))

    def test_export(self):
        for audit_done, use_auto, expected in ((False, None, {"i0"}), (True, None, {"i0", "i1", "i2"}),
                                               (True, False, {"i0", "i1"})):
            with self.subTest(audit_done=audit_done, use_auto=use_auto), tempfile.TemporaryDirectory() as root:
                self.rows = []
                self.session(root, audit_done)
                if use_auto is not None:
                    write_json(os.path.join(root, "meta.json"), dict(use_auto=use_auto))
                out = os.path.join(root, "out")
                table = export(root, out)
                self.assertEqual(set(table["item_id"]), expected)
                with open(os.path.join(out, "training", "labels", "old_T_i0_0.txt")) as fh:
                    cls, cx, *_ = fh.read().split()
                self.assertEqual(cls, "0")
                self.assertAlmostEqual(float(cx), (720 - 238) / 512, places=4)
                png = cv2.imread(os.path.join(out, "training", "images", "old_T_i0_0.png"), -1)
                self.assertEqual((png.shape, png.dtype, int(png[0, 0])), ((512, 512), np.uint8, 127))
                self.assertTrue(os.path.isfile(os.path.join(out, "training", "images_raw", "old_T_i0_0.tif")))

    def test_levels(self):
        ramp = np.tile(np.linspace(1000, 3000, 750).astype(np.uint16), (750, 1))
        for levels in ("crop", "item"):
            with self.subTest(levels=levels), tempfile.TemporaryDirectory() as root:
                self.rows = []
                self.session(root, True)
                write_image(os.path.join(root, "images", "i0.tif"), ramp)
                table = export(root, os.path.join(root, "out"), levels=levels).set_index("item_id")
                png = cv2.imread(os.path.join(root, "out", "training", "images", "old_T_i0_0.png"), -1)
                lo, hi = np.percentile(ramp[238:, 238:], (0.1, 99.9))   # i0's patch starts at 238
                if levels == "crop":   # own percentiles: full 0-255 range
                    self.assertEqual((png.min(), png.max()), (0, 255))
                    self.assertAlmostEqual(table.loc["i0", "low"], lo, places=3)
                    self.assertAlmostEqual(table.loc["i0", "high"], hi, places=3)
                else:                  # item low 0 / high 200: everything saturates
                    self.assertEqual((png.min(), png.max()), (255, 255))
                self.assertEqual(table.loc["i0", "levels"], levels)
                self.assertEqual(table.loc["i1", "levels"], "item")   # 8-bit image: item levels always

    def test_unreviewed_and_noisy(self):
        with tempfile.TemporaryDirectory() as root:
            self.rows = []
            self.session(root, True)
            for key, queue in (("i4", "review"), ("i5", "noisy")):
                write_image(os.path.join(root, "images", f"{key}.png"), np.full((512, 512), 100, np.uint8))
                write_json(pre_path(root, key), dict(boxes=[make_box(10, 10, 50, 50, GLIA)],
                                                     suspects=[dict(make_box(90, 90, 130, 130, GLIA), why="t")]))
                self.rows.append(dict(self.rows[-1], item_id=key, queue=queue, image=f"images/{key}.png"))
            pd.DataFrame(self.rows).to_csv(os.path.join(root, "items.csv"), index=False)
            write_json(os.path.join(root, "meta.json"), dict(use_unreviewed=True))
            table = export(root, os.path.join(root, "out")).set_index("item_id")
            self.assertEqual(set(table.index), {"i0", "i1", "i2", "i4"})   # unsure i3 and noisy i5 left out
            self.assertEqual((table.loc["i4", "how"], table.loc["i4", "glia"]), ("unreviewed", 1))   # no suspect

    def test_every_box_is_whole_in_some_patch(self):
        boxes = [make_box(x, y, x + 60, y + 60, GLIA) for x in (0, 240, 480, 690) for y in (0, 300, 690)]
        picked = patches_for(boxes, 750, 750, 512)
        self.assertTrue(all(max(visible(b, x, y, 512) for x, y in picked) > 0.999 for b in boxes))
        self.assertEqual(len(patches_for(boxes[:1], 750, 750, 512)), 1)


class HardmineTest(unittest.TestCase):
    def test_crop_stays_inside_and_centres_the_cell(self):
        self.assertEqual(place(1000, 1000, 2048, 2048, 512), (744, 744))
        self.assertEqual(place(10, 2040, 2048, 2048, 512), (0, 1536))

    def test_selection_order_and_counts(self):
        rows = [dict(sample=s, stratum=st, cand_id=f"{s}{st}{k}") for s in ("A", "B")
                for st in GLIA_STRATA + ("random", "dim") for k in range(4)]
        out = select(pd.DataFrame(rows), 2, 1, 0)
        self.assertEqual(len(out), 2 * (2 * len(GLIA_STRATA) + 1))
        self.assertNotIn("dim", set(out["stratum"]))
        self.assertEqual(list(out["stratum"].iloc[-2:]), ["random", "random"])
        self.assertEqual(list(out["sample"].iloc[:2]), ["A", "B"])   # samples take turns

    def test_crop_boxes(self):
        dets = pd.DataFrame([dict(detection_id="t", x1=100, y1=100, x2=140, y2=140, cls="glia"),
                             dict(detection_id="in", x1=300, y1=300, x2=340, y2=340, cls="neuron"),
                             dict(detection_id="edge", x1=80, y1=500, x2=120, y2=540, cls="neuron"),
                             dict(detection_id="out", x1=700, y1=700, x2=740, y2=740, cls="neuron")])
        boxes = crop_boxes(dets, {"t": "hard example (dn_glia)"}, 90, 90, 512, 0.3)
        self.assertEqual([(b["cls"], b["flag"]) for b in boxes],
                         [(1, "hard example (dn_glia)"), (0, "model box"), (0, "model box")])
        self.assertEqual((boxes[0]["x1"], boxes[2]["y2"]), (10.0, 450.0))


class Attach16BitTest(unittest.TestCase):
    def run_swap(self, root, swap_channels, extra=(), tiff_name="v.tif"):
        rng = np.random.default_rng(1)
        raw = np.stack([rng.integers(500, 9000, (100, 100)), rng.integers(500, 9000, (100, 100)),
                        np.zeros((100, 100))], axis=-1).astype(np.uint16)
        for sub in ("s/images", "png", "t/train/images", "t/val/images"):
            os.makedirs(os.path.join(root, sub))
        # a TIFF under another name = no original for this PNG
        tifffile.imwrite(os.path.join(root, "t/train/images", tiff_name), raw[..., [1, 0, 2]] if swap_channels else raw)
        png = os.path.join(root, "png", "v_ch2.png")
        write_image(png, np.clip(raw[..., 1] / 8000 * 255, 0, 255).astype(np.uint8))
        session = os.path.join(root, "s")
        row = dict.fromkeys(ITEM_COLS, "") | dict(item_id="a", queue="review", priority=0, image="images/a.png",
                                                  low=0, high=255, source_path=png)
        pd.DataFrame([row]).to_csv(os.path.join(session, "items.csv"), index=False)
        write_json(os.path.join(session, "meta.json"), dict(args=dict(scale=1.5)))
        code = attach_16bit.main([session, "--tiffs", os.path.join(root, "t"), *extra])
        return code, load_items(session).iloc[0], session

    def test_switches_only_when_the_content_matches(self):
        with tempfile.TemporaryDirectory() as root:
            code, item, session = self.run_swap(root, False)
            image = read_image(os.path.join(session, item["image"]))
            self.assertEqual((code, item["image"], image.dtype, image.shape), (0, "images/a.tif", np.uint16, (150, 150)))
            self.assertGreater(item["high"], 8000)
        with tempfile.TemporaryDirectory() as root:
            code, item, _ = self.run_swap(root, True)
            self.assertEqual((code, item["image"]), (1, "images/a.png"))

    def test_missing_original_keeps_the_png_only_when_allowed(self):
        for extra, code in (((), 1), (("--allow-missing",), 0)):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as root:
                got, item, _ = self.run_swap(root, False, extra, tiff_name="other.tif")
                self.assertEqual((got, item["image"], float(item["high"])), (code, "images/a.png", 255.0))


if __name__ == "__main__":
    unittest.main()

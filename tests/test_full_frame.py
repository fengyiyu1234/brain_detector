import os
import tempfile
import unittest

import cv2
import numpy as np
from ultralytics.cfg import get_cfg

from src.training.full_frame import FullFrameDataset, FullFrameOrAffine
from src.training.train_yolo import TRAIN6

BLANK = 114


class TestFullFrame(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for d in ("images", "labels"):
            os.makedirs(f"{self.tmp.name}/{d}")
        rng = np.random.default_rng(0)
        for k in range(8):    # one bright, non-square cell per image, off centre
            img = np.full((512, 512), 20, np.uint8)
            x, y = rng.integers(150, 300, 2)
            img[y:y + 30, x:x + 60] = 250
            cv2.imwrite(f"{self.tmp.name}/images/{k}.png", img)
            with open(f"{self.tmp.name}/labels/{k}.txt", "w") as f:
                f.write(f"0 {(x + 30) / 512} {(y + 15) / 512} {60 / 512} {30 / 512}\n")

    def dataset(self, mosaic, p):
        keys = ("degrees", "translate", "scale", "flipud", "fliplr")
        hyp = get_cfg(overrides=dict({k: TRAIN6[k] for k in keys}, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=mosaic,
                                     task="detect", augmentations=[]))
        ds = FullFrameDataset(img_path=f"{self.tmp.name}/images", imgsz=512, augment=True, hyp=hyp,
                              data=dict(names={0: "n"}, nc=1, channels=3), task="detect")
        self.set_p(ds, p)
        return ds, hyp

    def set_p(self, ds, p):
        step, = [t for t in ds.transforms.transforms[0].transforms if isinstance(t, FullFrameOrAffine)]
        self.assertEqual(step.p, 0.5)
        step.p = p

    def check_full(self, ds):
        shapes = set()
        for i in range(48):
            s = ds[i % 8]
            img = s["img"].numpy()[0]
            self.assertEqual(img.shape, (512, 512))
            self.assertFalse((img == BLANK).any())
            mask = np.zeros_like(img, bool)
            for x, y, w, h in s["bboxes"].numpy() * 512:
                x1, y1, x2, y2 = np.round([x - w / 2, y - h / 2, x + w / 2, y + h / 2]).astype(int)
                mask[y1:y2, x1:x2] = True
                if (round(w), round(h)) in ((60, 30), (30, 60)):
                    shapes.add((round(w), round(h)))
                    self.assertGreater(img[y1 + 1:y2 - 1, x1 + 1:x2 - 1].min(), 200)
        self.assertEqual(shapes, {(60, 30), (30, 60)})    # both orientations, boxes still on the cells

    def test_full_frame_has_no_blank_and_boxes_follow(self):
        self.check_full(self.dataset(0.0, 1.0)[0])
        self.check_full(self.dataset(1.0, 1.0)[0])

    def test_kept_when_mosaic_closes(self):
        ds, hyp = self.dataset(1.0, 1.0)
        ds.close_mosaic(hyp)
        self.set_p(ds, 1.0)
        self.check_full(ds)

    def test_other_half_still_rotates(self):
        ds, _ = self.dataset(0.0, 0.0)
        blank = [(ds[i % 8]["img"].numpy() == BLANK).mean() > 0.01 for i in range(24)]
        self.assertGreater(np.mean(blank), 0.8)


if __name__ == "__main__":
    unittest.main()

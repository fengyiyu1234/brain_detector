"""Ultralytics trainer whose images look like the pipeline's: 512 px patches filled to every edge.

The pipeline sends whole patches with no blank area, but free rotation and shifting leave blank (gray)
corners on nearly every training image, and Ultralytics' validation adds a 16 px blank border. Here half of
the training images are only flipped and turned by 90 degrees, and validation adds no border.
"""
from __future__ import annotations

import random

from ultralytics.data.augment import RandomPerspective
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

FULL_FRAME_P = 0.5


class FullFrameOrAffine:
    """With probability p keep the frame full (crop the mosaic centre, maybe transpose), else use `affine`.

    Transposing plus the random flips that follow gives every 90 degree turn.
    """

    def __init__(self, affine: RandomPerspective, p: float):
        self.affine, self.p = affine, p
        self.crop = RandomPerspective(degrees=0.0, translate=0.0, scale=0.0, size=affine.size)

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.p:
            return self.affine(labels)
        labels = self.crop(labels)
        if random.random() < 0.5:
            labels["img"] = labels["img"].swapaxes(0, 1).copy()
            boxes = labels["instances"]
            boxes.convert_bbox("xyxy")
            boxes.update(boxes.bboxes[:, [1, 0, 3, 2]], boxes.segments[..., ::-1])
        return labels


class FullFrameDataset(YOLODataset):
    def build_transforms(self, hyp=None):    # called again when mosaic is switched off
        transforms = super().build_transforms(hyp)
        if self.augment:
            steps = transforms.transforms[0].transforms    # mosaic, copy-paste, affine; MixUp shares it
            i, = [k for k, t in enumerate(steps) if isinstance(t, RandomPerspective)]
            steps[i] = FullFrameOrAffine(steps[i], FULL_FRAME_P)
        return transforms


class FullFrameTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        if mode == "val":
            return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=False, stride=stride)
        return FullFrameDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True,
                                hyp=self.args, stride=stride, task=self.args.task, data=self.data,
                                prefix="train: ")

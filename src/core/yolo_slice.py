"""YOLO sliding-window detection of one tile slice (shared by worker.py and the 3D GT model
comparison, src/validation/model_eval.py). No torch / ultralytics import: the model is
passed in."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.patch_grid import padded_size, patch_origins
from src.utils.image import normalize_for_detection

BATCH_SIZE = 4
CANDIDATE_COLUMNS = ["x1", "y1", "x2", "y2", "score", "label", "patch_x", "patch_y"]


def yolo_settings(dp: dict) -> dict:
    """Normalisation, window and threshold settings from config['detection_params']."""
    yolo_dp = dp.get('yolo', {})
    return dict(
        norm_low=yolo_dp.get('norm_low', dp.get('normalize_PERCENTILE_LOW', 0.1)),
        norm_high=yolo_dp.get('norm_high', dp.get('normalize_PERCENTILE_HIGH', 99.9)),
        xsize=dp['xsize'], ysize=dp['ysize'], step=dp['step'],
        conf_thresh=yolo_dp.get('conf_thresh', dp.get('conf_thresh', dp.get('tHRESHOLD', 0.25))),
        nms_iou=yolo_dp.get('nms_iou', dp.get('nms_iou', dp.get('mINIOU', 0.45))))


def yolo_slice_candidates(model, img_raw: np.ndarray, settings: dict, device,
                          conf=None, region=None) -> np.ndarray:
    """(n, 8) float array x1 y1 x2 y2 score label patch_x patch_y: the model's boxes on
    every full patch of the slice, in tile pixels, before the per-tile NMS.

    conf: confidence threshold (default settings['conf_thresh']). region: (x0, y0, x1, y1);
    only patches overlapping it are run (the patches a box overlapping it can come from)."""
    if img_raw.ndim == 3:
        img_raw = img_raw[:, :, 0]
    H0, W0 = img_raw.shape[:2]
    norm_img = normalize_for_detection(img_raw, settings['norm_low'], settings['norm_high'])
    img_infer = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2BGR)

    xsize, ysize, step_win = settings['xsize'], settings['ysize'], settings['step']
    H_pad = padded_size(H0, ysize, step_win)
    W_pad = padded_size(W0, xsize, step_win)
    fullimg_pad = np.zeros((H_pad, W_pad, 3), dtype=np.uint8)
    fullimg_pad[0:H0, 0:W0] = img_infer

    conf_thresh = settings['conf_thresh'] if conf is None else conf
    nms_iou = settings['nms_iou']
    raw_det_chunks = []
    batch_patches, batch_coords = [], []

    def _flush_yolo_batch(patches, coords):
        results = model.predict(patches, device=device, verbose=False, conf=conf_thresh, iou=nms_iou)
        for k, res in enumerate(results):
            if len(res.boxes) > 0:
                bx, by = coords[k]
                boxes = res.boxes.xyxy.cpu().numpy() + np.array([bx, by, bx, by])
                scores = res.boxes.conf.cpu().numpy()
                labels = res.boxes.cls.cpu().numpy()
                patch_coords = np.tile(np.array([[bx, by]]), (len(boxes), 1))
                raw_det_chunks.append(np.hstack((
                    boxes, scores[:, np.newaxis], labels[:, np.newaxis], patch_coords)))

    # 只取完整 patch：多切的窄 patch 会在 tile 右/下边缘检出过多细胞（见 patch_grid）
    for x in patch_origins(W0, xsize, step_win):
        for y in patch_origins(H0, ysize, step_win):
            if region is not None and (x >= region[2] or x + xsize <= region[0]
                                       or y >= region[3] or y + ysize <= region[1]):
                continue
            patch = fullimg_pad[y:y+ysize, x:x+xsize]
            if patch.max() < 10:
                continue
            batch_patches.append(patch)
            batch_coords.append((x, y))
            if len(batch_patches) == BATCH_SIZE:
                _flush_yolo_batch(batch_patches, batch_coords)
                batch_patches, batch_coords = [], []
    if batch_patches:
        _flush_yolo_batch(batch_patches, batch_coords)

    return (np.concatenate(raw_det_chunks, axis=0) if raw_det_chunks else np.empty((0, 8)))

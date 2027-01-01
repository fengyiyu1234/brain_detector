"""Before the per-tile NMS: drop YOLO boxes cut by a patch edge when a full box of the same
cell exists.

YOLO runs on xsize x ysize patches with stride `step` (512 / 384: 128 px overlap). A cell
in the overlap is seen by two patches; the patch whose edge crosses the cell sees only
part of it and boxes that part, clipped at its own edge. The per-tile NMS then ranks the
two boxes by score only, so a half box with the higher score can suppress the full box.
This rule runs first, on one slice's candidates of all classes.

A box is *cut* when one of its sides lies on an inner edge of its own patch (within
`edge_tol` px; the tile border does not count), *full* when none does. A cut box b and
a full box f are one cell when all of these hold:

  cover     the intersection covers more than `min_cover` of b's area;
  crossing  on every cut side, f reaches past the patch edge by at least
            `min_extend_px` (the cell goes on beyond the edge b saw, which also means f
            comes from another patch);
  aligned   on every side b does not have cut, f's side lies within
            max(`align_px`, `align_frac` x f's size on that axis) of b's side. A
            neighbouring small cell inside a large glia box fails this.

IoU is not used: a half box and its full box differ in size, so their IoU is low.
Matched cut boxes are dropped (whatever their score); among several full boxes the one
with the smallest alignment error wins. Classes may differ, with glia first: a dropped
glia box makes its full box glia. Cut boxes without a full box are kept and go through
the NMS as before; full boxes are never dropped here.
"""
from __future__ import annotations

import numpy as np

from src.core.patch_grid import padded_size

CUT_DEFAULTS = {"edge_tol": 2.0, "min_cover": 0.7, "min_extend_px": 3.0,
                "align_px": 3.0, "align_frac": 0.2}
GLIA = 1        # YOLO class index of glia (model_classes.yolo: 0 neuron, 1 glia)

# sides: 0 left (x1), 1 top (y1), 2 right (x2), 3 bottom (y2)


def cut_sides(boxes, patch_xy, tile_hw, patch_size, step, edge_tol=CUT_DEFAULTS["edge_tol"]):
    """(n, 4) bool: which sides of each box lie on an inner edge of its own patch.

    boxes (n, 4) x1 y1 x2 y2 in tile pixels; patch_xy (n, 2) patch origin; tile_hw (H, W);
    patch_size (xsize, ysize)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    px, py = (np.asarray(patch_xy, dtype=float).reshape(-1, 2)[:, k] for k in (0, 1))
    height, width = tile_hw
    xsize, ysize = patch_size
    right = np.minimum(px + xsize, padded_size(width, xsize, step))
    bottom = np.minimum(py + ysize, padded_size(height, ysize, step))
    return np.column_stack((
        (px > 0) & (np.abs(boxes[:, 0] - px) <= edge_tol),
        (py > 0) & (np.abs(boxes[:, 1] - py) <= edge_tol),
        (right < width) & (np.abs(boxes[:, 2] - right) <= edge_tol),
        (bottom < height) & (np.abs(boxes[:, 3] - bottom) <= edge_tol)))


def match_cut_boxes(boxes, sides, params=None):
    """For each box: index of the full box it is a part of, or -1 (see module docstring).
    Also returns the cover (intersection / cut box area) of each match (NaN if none)."""
    p = {**CUT_DEFAULTS, **(params or {})}
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    sides = np.asarray(sides, dtype=bool).reshape(-1, 4)
    n = len(boxes)
    winner = np.full(n, -1)
    cover_out = np.full(n, np.nan)
    cut = sides.any(axis=1)
    full = np.flatnonzero(~cut)
    if not cut.any() or not len(full):
        return winner, cover_out
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    fw, fh = (x2 - x1)[full], (y2 - y1)[full]
    for b in np.flatnonzero(cut):
        if area[b] <= 0:
            continue
        inter = (np.maximum(0, np.minimum(x2[b], x2[full]) - np.maximum(x1[b], x1[full]))
                 * np.maximum(0, np.minimum(y2[b], y2[full]) - np.maximum(y1[b], y1[full])))
        cover = inter / area[b]
        ok = cover > p["min_cover"]
        error = np.zeros(len(full))
        for side, (edge, f_edge, f_size, outward) in enumerate((
                (x1[b], x1[full], fw, -1), (y1[b], y1[full], fh, -1),
                (x2[b], x2[full], fw, 1), (y2[b], y2[full], fh, 1))):
            if sides[b, side]:
                # the full box goes on past the edge where b was cut
                ok &= outward * (f_edge - edge) >= p["min_extend_px"]
            else:
                gap = np.abs(f_edge - edge)
                tol = np.maximum(p["align_px"], p["align_frac"] * f_size)
                ok &= gap <= tol
                error += gap / np.maximum(f_size, 1.0)
        if ok.any():
            candidates = np.flatnonzero(ok)
            best = candidates[np.argmin(error[candidates])]
            winner[b] = full[best]
            cover_out[b] = float(cover[best])
    return winner, cover_out


def drop_cut_boxes(det, tile_hw, patch_size, step, params=None):
    """One slice's YOLO candidates before NMS: (kept rows, winner index per row, cover).

    det: (n, >= 8) array x1 y1 x2 y2 score class patch_x patch_y (the worker's
    raw_detections layout). In the kept rows, a full box that absorbed a glia cut box has
    class GLIA. winner[i] is the row index of the full box that replaced row i, or -1."""
    det = np.asarray(det, dtype=float)
    if len(det) == 0:
        return det, np.full(0, -1), np.full(0, np.nan)
    p = {**CUT_DEFAULTS, **(params or {})}
    sides = cut_sides(det[:, :4], det[:, 6:8], tile_hw, patch_size, step, p["edge_tol"])
    winner, cover = match_cut_boxes(det[:, :4], sides, p)
    out = det.copy()
    for b in np.flatnonzero(winner >= 0):
        if int(round(det[b, 5])) == GLIA:
            out[winner[b], 5] = GLIA
    return out[winner < 0], winner, cover

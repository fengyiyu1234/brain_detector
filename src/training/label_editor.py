"""Boxes of one image and every change to them (used by label_app.py). No GUI in here."""
from __future__ import annotations

import copy

import numpy as np

from src.training.label_session import (
    DEFAULT_SIDE, GLIA, area, centre, clip_box, contains, make_box, noise_of, smooth, tuft_box)

DASH, GAP = 6.0, 5.0   # image pixels
MIN_SIDE = 6.0


class Editor:
    """image: 8-bit levels (tuft_box works in them)."""

    def __init__(self, image: np.ndarray, boxes: list):
        self.height, self.width = image.shape
        self._image = image
        self._smooth = None
        self.boxes = copy.deepcopy(boxes)
        self.undo_stack = []

    def _push(self):
        self.undo_stack.append(copy.deepcopy(self.boxes))
        del self.undo_stack[:-50]

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.boxes = self.undo_stack.pop()
        return True

    def at(self, x, y):
        """Index of the smallest box under the point, or None."""
        hits = [i for i, b in enumerate(self.boxes) if contains(b, x, y)]
        return min(hits, key=lambda i: area(self.boxes[i])) if hits else None

    def _usable(self, box):
        box = clip_box(box, self.width, self.height)
        if box is None or min(box["x2"] - box["x1"], box["y2"] - box["y1"]) < MIN_SIDE:
            return None
        return box

    def add(self, box) -> bool:
        box = self._usable(box)
        if box is None:
            return False
        self._push()
        self.boxes.append(box)
        return True

    def add_at(self, x, y, cls) -> bool:
        """A box of the usual size around the point; for glia it is fitted to the tuft."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if cls == GLIA:
            if self._smooth is None:
                self._smooth = smooth(self._image)
            box, _ = tuft_box(self._smooth, x, y, [centre(b) for b in self.boxes], noise_of(self._smooth))
            return self.add(dict(box, cls=GLIA, flag=""))
        half = DEFAULT_SIDE[cls] / 2
        return self.add(make_box(x - half, y - half, x + half, y + half, cls))

    def set_class(self, i, cls):
        self._push()
        self.boxes[i].update(cls=cls, flag="")

    def clear_flags(self, which):
        """Confirm every box for which which(box) is true."""
        if any(which(b) for b in self.boxes):
            self._push()
            self.boxes = [dict(b, flag="") if which(b) else b for b in self.boxes]

    def replace(self, i, box) -> bool:
        box = self._usable(box)
        if box is None:
            return False
        self._push()
        self.boxes[i] = make_box(box["x1"], box["y1"], box["x2"], box["y2"], self.boxes[i]["cls"])
        return True

    def delete(self, i):
        self._push()
        self.boxes.pop(i)

    def grip_at(self, x, y, reach, selected=None):
        """(index, x side, y side) of the corner under the point; a side is "x1" / "x2" / ""
        (not moved). The selected box goes first and can also be taken by its sides, so a
        neighbour's corner never gets in the way. None when nothing is near."""
        def corner(i):
            b = self.boxes[i]
            sx = min(("x1", "x2"), key=lambda k: abs(b[k] - x))
            sy = min(("y1", "y2"), key=lambda k: abs(b[k] - y))
            return max(abs(b[sx] - x), abs(b[sy] - y)), (i, sx, sy)

        if selected is not None:
            b = self.boxes[selected]
            distance, (_, sx, sy) = corner(selected)
            if distance <= reach:
                return selected, sx, sy
            if b["y1"] < y < b["y2"] and abs(b[sx] - x) <= reach:
                return selected, sx, ""
            if b["x1"] < x < b["x2"] and abs(b[sy] - y) <= reach:
                return selected, "", sy
        near = [c for c in map(corner, range(len(self.boxes))) if c[0] <= reach]
        return min(near)[1] if near else None


def line_segments(box: dict, dashed: bool) -> list:
    """[(start, vector)] in (y, x) for the four sides; dashes start and end at the corners."""
    corners = [(box["y1"], box["x1"]), (box["y1"], box["x2"]), (box["y2"], box["x2"]), (box["y2"], box["x1"])]
    out = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        a, b = np.array(a, float), np.array(b, float)
        length = float(np.abs(b - a).sum())
        count = max(1, int(round((length + GAP) / (DASH + GAP)))) if dashed else 1
        dash = max((length - (count - 1) * GAP) / count, 1.0) if count > 1 else length
        step = (length - dash) / (count - 1) if count > 1 else 0.0
        unit = (b - a) / max(length, 1e-9)
        out += [(a + unit * k * step, unit * dash) for k in range(count)]
    return out


def handle_segments(box: dict, size: float) -> list:
    """Small squares on the corners and sides of the selected box."""
    xm, ym = centre(box)
    out = []
    for x in (box["x1"], xm, box["x2"]):
        for y in (box["y1"], ym, box["y2"]):
            if (x, y) != (xm, ym):
                out += line_segments(make_box(x - size, y - size, x + size, y + size, 0), False)
    return out

"""Label sessions: the folder format shared by the prep script, the label UI and the export.

  <session>/items.csv          one row per image, see ITEM_COLS
            images/<id>.png|tif    the image to label (2D, 8- or 16-bit)
            stacks/<id>.tif        optional: neighbouring layers (z, y, x) for viewing only
            pre/<id>.json          automatic boxes and suspects (never edited)
            labels/<id>.json       the reviewed answer, written by the UI
            meta.json              how the session was made

Boxes are dicts x1, y1, x2, y2 (pixels of the image), cls (0 neuron, 1 glia), flag
("" = reliable, otherwise why it is not). Suspects are possible missed cells: same keys plus why.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pandas as pd

CLASSES = ("neuron", "glia")
NEURON, GLIA = 0, 1
# Median box side of the user's own labels (VER3, 512 px crops at raw scale).
DEFAULT_SIDE = {NEURON: 39.0, GLIA: 60.0}

QUEUES = ("review", "audit", "auto")
STATUSES = ("correct", "edited", "unsure", "exclude")
ITEM_COLS = ["item_id", "source", "split", "queue", "priority", "reasons", "image", "stack",
             "stack_center", "other", "low", "high", "source_path"]

TUFT_MIN, TUFT_MAX = 25.0, 135.0   # glia box side range of the user's own labels


# ── Files ───────────────────────────────────────────────────────────────────

def write_json(path: str, data) -> None:
    """Write through a temporary file, so an interrupted save never leaves half a label."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise ValueError(f"cannot read image {path}")
    return image if image.ndim == 2 else image[..., 0]


def write_image(path: str, image: np.ndarray) -> None:
    ok, data = cv2.imencode(os.path.splitext(path)[1], image)
    if not ok:
        raise ValueError(f"cannot encode {path}")
    with open(path, "wb") as fh:
        fh.write(data.tobytes())


def to_8bit(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """8-bit version with the levels low / high (same formula as normalize_for_detection)."""
    if image.dtype == np.uint8 and low == 0 and high == 255:
        return image
    scaled = (np.clip(image.astype(np.float32), low, high) - low) / (high - low + 1e-8) * 255.0
    return scaled.astype(np.uint8)


def load_items(session: str) -> pd.DataFrame:
    items = pd.read_csv(os.path.join(session, "items.csv"), dtype={"item_id": str},
                        keep_default_na=False)
    for col in ("low", "high", "priority", "stack_center"):
        items[col] = pd.to_numeric(items[col], errors="coerce")
    return items


def label_path(session: str, item_id: str) -> str:
    return os.path.join(session, "labels", f"{item_id}.json")


def pre_path(session: str, item_id: str) -> str:
    return os.path.join(session, "pre", f"{item_id}.json")


# ── Boxes ───────────────────────────────────────────────────────────────────

def make_box(x1, y1, x2, y2, cls, flag="", **extra) -> dict:
    return dict(x1=round(float(min(x1, x2)), 2), y1=round(float(min(y1, y2)), 2),
                x2=round(float(max(x1, x2)), 2), y2=round(float(max(y1, y2)), 2),
                cls=int(cls), flag=flag, **extra)


def clip_box(box: dict, width: int, height: int):
    """The box cut to the image, or None when nothing is left."""
    out = dict(box, x1=max(0.0, box["x1"]), y1=max(0.0, box["y1"]),
               x2=min(float(width), box["x2"]), y2=min(float(height), box["y2"]))
    return out if out["x2"] - out["x1"] >= 2 and out["y2"] - out["y1"] >= 2 else None


def centre(box: dict) -> tuple[float, float]:
    return (box["x1"] + box["x2"]) / 2, (box["y1"] + box["y2"]) / 2


def area(box: dict) -> float:
    return max(0.0, box["x2"] - box["x1"]) * max(0.0, box["y2"] - box["y1"])


def intersection(a: dict, b: dict) -> float:
    return (max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
            * max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])))


def iou(a: dict, b: dict) -> float:
    inter = intersection(a, b)
    return inter / max(area(a) + area(b) - inter, 1e-9)


def contains(box: dict, x: float, y: float, margin: float = 0.0) -> bool:
    return (box["x1"] - margin <= x <= box["x2"] + margin
            and box["y1"] - margin <= y <= box["y2"] + margin)


def same_cell(a: dict, b: dict) -> bool:
    return iou(a, b) > 0.1 or contains(a, *centre(b)) or contains(b, *centre(a))


def same_boxes(a: list, b: list) -> bool:
    """Same cells, classes and positions (order and flags do not matter)."""
    key = lambda boxes: sorted((x["cls"], round(x["x1"], 1), round(x["y1"], 1),
                                round(x["x2"], 1), round(x["y2"], 1)) for x in boxes)
    return key(a) == key(b)


def yolo_lines(boxes: list, width: int, height: int) -> str:
    lines = []
    for b in boxes:
        cx, cy = centre(b)
        lines.append(f"{b['cls']} {cx / width:.6f} {cy / height:.6f} "
                     f"{(b['x2'] - b['x1']) / width:.6f} {(b['y2'] - b['y1']) / height:.6f}")
    return "".join(line + "\n" for line in lines)


# ── Glia tufts ──────────────────────────────────────────────────────────────

def smooth(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), 2.5).astype(np.float32)


def noise_of(smoothed: np.ndarray) -> float:
    med = np.median(smoothed)
    return float(1.4826 * np.median(np.abs(smoothed - med)))


def tuft_box(smoothed: np.ndarray, x: float, y: float, others=(), noise: float | None = None,
             window: int = 80) -> tuple[dict, str]:
    """Box around the bright tuft (soma + processes) at (x, y).

    others: centres of the other labelled cells; a pixel belongs to the nearest centre, so
    touching cells are split between them. Returns (box, reason); reason "" = reliable.
    An unreliable box falls back to the default glia size when the tuft is too small.
    """
    height, width = smoothed.shape
    noise = noise_of(smoothed) if noise is None else noise
    x0, y0 = int(np.clip(x - window, 0, width - 1)), int(np.clip(y - window, 0, height - 1))
    x1, y1 = int(np.clip(x + window, 1, width)), int(np.clip(y + window, 1, height))
    half = DEFAULT_SIDE[GLIA] / 2
    fallback = make_box(x - half, y - half, x + half, y + half, GLIA)
    win = smoothed[y0:y1, x0:x1]
    if min(win.shape) < 8:
        return fallback, "edge"
    ring = np.concatenate([win[0], win[-1], win[:, 0], win[:, -1]])
    base, peak = float(np.percentile(ring, 30)), float(np.percentile(win, 99))
    mask = win > base + max(0.15 * (peak - base), 4 * noise, 6.0)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mine = (xx - x) ** 2 + (yy - y) ** 2
    for ox, oy in others:
        if abs(ox - x) + abs(oy - y) > 1:
            mask &= mine <= (xx - ox) ** 2 + (yy - oy) ** 2
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    px, py = int(x) - x0, int(y) - y0
    near = labels[max(0, py - 6):py + 7, max(0, px - 6):px + 7]
    near = near[near > 0]
    if not near.size:
        return fallback, "no_signal"
    left, top, w, h, _ = stats[np.bincount(near).argmax()]
    box = make_box(x0 + left - 2, y0 + top - 2, x0 + left + w + 2, y0 + top + h + 2, GLIA)
    box = clip_box(box, width, height)
    side = max(box["x2"] - box["x1"], box["y2"] - box["y1"])
    if side < TUFT_MIN:
        return fallback, "small"
    cut = ((left == 0 and x0 > 0) or (top == 0 and y0 > 0)
           or (left + w == x1 - x0 and x1 < width) or (top + h == y1 - y0 and y1 < height))
    if side > TUFT_MAX or cut:
        return box, "large"
    return box, ""


def flag_crowded(boxes: list, overlap: float = 0.35) -> None:
    """Flag glia whose boxes overlap a lot: how to split them is a human decision."""
    glia = [b for b in boxes if b["cls"] == GLIA]
    for i, a in enumerate(glia):
        for b in glia[i + 1:]:
            if intersection(a, b) > overlap * min(area(a), area(b)):
                a["flag"] = a["flag"] or "crowded"
                b["flag"] = b["flag"] or "crowded"


def find_tufts(smoothed: np.ndarray, known: list, min_z: float = 8.0) -> list:
    """Bright, compact, glia-sized regions away from every known box (possible missed glia)."""
    height, width = smoothed.shape
    small = cv2.resize(smoothed, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    back = cv2.medianBlur(np.clip(small, 0, 255).astype(np.uint8), 41).astype(np.float32)
    back = cv2.resize(back, (width, height), interpolation=cv2.INTER_LINEAR)
    diff = smoothed - back
    noise = max(noise_of(diff), 0.5)
    mask = (diff > max(min_z * noise, 12.0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i, (left, top, w, h, pixels) in enumerate(stats[1:count], start=1):
        if min(w, h) < 20 or max(w, h) > TUFT_MAX or max(w, h) < TUFT_MIN or max(w, h) > 2.5 * min(w, h):
            continue
        if pixels < 0.4 * w * h or pixels < 450:
            continue
        # brighter than the tissue on every side: at a tissue border one side is as bright
        x0, y0, x1, y1 = max(0, left - 14), max(0, top - 14), left + w + 14, top + h + 14
        win, own = smoothed[y0:y1, x0:x1], labels[y0:y1, x0:x1] == i
        near = cv2.dilate(own.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        around = win[~near]
        if not around.size or np.median(win[own]) < np.percentile(around, 90) + max(6 * noise, 15.0):
            continue
        box = make_box(left - 2, top - 2, left + w + 2, top + h + 2, GLIA)
        if not any(same_cell(box, k) for k in known):
            out.append(clip_box(box, width, height))
    return out

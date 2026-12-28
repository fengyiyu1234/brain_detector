"""Export a label session as YOLO training data (512 px PNG + txt).

Used images: reviewed ones answered "correct" or "edited", and the automatic queue once its
random audit is finished, unless the session's meta.json says "use_auto": false (set when the
audit showed the automatic queue is not good enough). "unsure", "exclude" and unanswered images are left out,
except that "use_unreviewed": true in meta.json also takes unanswered review images with their
automatic boxes (magenta suspects left out). Queues "duplicate" and "noisy" are never exported.
Images larger than --patch are cut into as few patches as cover every cell; a cell cut by a
patch border keeps its visible part when at least --min-visible of it is inside.
16-bit patches are scaled to 8-bit with each patch's own 0.1 / 99.9 percentiles (--levels crop,
the default, as new_MADMdata/normalize_crops_to_png.py and VER4), or with the item's low / high,
the whole-slice range inference uses (--levels item); the 16-bit patch is saved next to the PNG
in images_raw/. 8-bit images always use the item's low / high.

  python -m src.training.export_labels Y:/Fengyi/MADM_training/label_sessions/T_x1.5 --report
  python -m src.training.export_labels Y:/Fengyi/MADM_training/label_sessions/T_x1.5 \
      --out Y:/Fengyi/MADM_training/exports/T_x1.5
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from src.training.label_session import (
    area, clip_box, label_path, load_items, pre_path, read_image, read_json, to_8bit, write_image,
    yolo_lines)


# duplicate: the other channel of the view is used instead; noisy: image too noisy to train on
SKIP_QUEUES = ("duplicate", "noisy")


def answers(session: str, items: pd.DataFrame) -> dict:
    return {i: read_json(label_path(session, i)) for i in items["item_id"]
            if os.path.isfile(label_path(session, i))}


def report(items: pd.DataFrame, done: dict) -> dict:
    out = {}
    for queue, part in items.groupby("queue"):
        status = [done[i]["status"] if i in done else "open" for i in part["item_id"]]
        out[queue] = pd.Series(status).value_counts().to_dict()
        print(f"{queue:7s} {len(part):5d} images  {out[queue]}")
    seconds = [d["seconds"] for d in done.values()]
    if seconds:
        print(f"median {np.median(seconds):.0f} s per answered image")
    audit = out.get("audit", {})
    judged = audit.get("correct", 0) + audit.get("edited", 0)
    if judged:
        print(f"audit: {audit.get('edited', 0)} of {judged} automatic images needed a change")
    return out


def patches_for(boxes: list, width: int, height: int, size: int) -> list[tuple[int, int]]:
    """Fewest corner-aligned patches (greedy) so that every box lies best in one of them."""
    starts = lambda n: sorted({int(round(v)) for v in np.linspace(0, max(n - size, 0), int(np.ceil(n / size)))})
    grid = [(x, y) for y in starts(height) for x in starts(width)]
    share = np.array([[visible(b, x, y, size) for b in boxes] for x, y in grid]).reshape(len(grid), len(boxes))
    if not boxes:
        return grid[:1]
    good = share >= share.max(axis=0) - 1e-6
    left, picked = np.ones(len(boxes), bool), []
    while left.any():
        best = int((good & left).sum(axis=1).argmax())
        picked.append(grid[best])
        left &= ~good[best]
    return picked


def visible(box: dict, x: int, y: int, size: int) -> float:
    cut = clip_box(dict(box, x1=box["x1"] - x, x2=box["x2"] - x, y1=box["y1"] - y, y2=box["y2"] - y), size, size)
    return area(cut) / max(area(box), 1e-9) if cut else 0.0


def cut_patch(image: np.ndarray, boxes: list, x: int, y: int, size: int, min_visible: float):
    patch = np.zeros((size, size), image.dtype)
    part = image[y:y + size, x:x + size]
    patch[:part.shape[0], :part.shape[1]] = part
    kept = [clip_box(dict(b, x1=b["x1"] - x, x2=b["x2"] - x, y1=b["y1"] - y, y2=b["y2"] - y), size, size)
            for b in boxes if visible(b, x, y, size) >= min_visible]
    return patch, [b for b in kept if b]


LEVELS = ("crop", "item")
CROP_PERCENTILES = (0.1, 99.9)


def crop_8bit(patch: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """8-bit patch with its own 0.1 / 99.9 percentiles (rounded, as normalize_crops_to_png.py);
    None when the patch is flat."""
    low, high = (float(v) for v in np.percentile(patch, CROP_PERCENTILES))
    if high <= low:
        return None
    scaled = (patch.astype(np.float64) - low) * (255.0 / (high - low))
    return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8), low, high


def export(session: str, out: str, size: int = 512, min_visible: float = 0.3,
           levels: str = "crop") -> pd.DataFrame:
    if levels not in LEVELS:
        raise ValueError(f"levels must be one of {LEVELS}")
    if os.path.exists(os.path.join(out, "manifest.csv")):
        raise SystemExit(f"{out} already holds an export; choose another --out")
    items = load_items(session)
    done = answers(session, items)
    open_audit = [i for i in items.loc[items["queue"] == "audit", "item_id"] if i not in done]
    meta = os.path.join(session, "meta.json")
    settings = read_json(meta) if os.path.isfile(meta) else {}
    use_auto = not open_audit and settings.get("use_auto", True)
    use_unreviewed = not open_audit and settings.get("use_unreviewed", False)
    if open_audit:
        print(f"{len(open_audit)} audit images are not answered yet: the automatic queue is left out")
    elif not use_auto:
        print('meta.json has "use_auto": false: the automatic queue is left out')
    rows = []
    for item in items.to_dict("records"):
        key = item["item_id"]
        if item["queue"] in SKIP_QUEUES:
            continue
        if key in done:
            if done[key]["status"] not in ("correct", "edited"):
                continue
            boxes, how = done[key]["boxes"], done[key]["status"]
        elif item["queue"] == "auto" and use_auto:
            boxes, how = read_json(pre_path(session, key))["boxes"], "auto"
        elif item["queue"] == "review" and use_unreviewed:
            boxes, how = read_json(pre_path(session, key))["boxes"], "unreviewed"
        else:
            continue
        image = read_image(os.path.join(session, item["image"]))
        for k, (x, y) in enumerate(patches_for(boxes, image.shape[1], image.shape[0], size)):
            patch, kept = cut_patch(image, boxes, x, y, size, min_visible)
            name = f"{item['source']}_{key}_{k}"
            for sub in ("images", "labels") + (("images_raw",) if patch.dtype == np.uint16 else ()):
                os.makedirs(os.path.join(out, item["split"], sub), exist_ok=True)
            # percentiles of the image part only: a patch at the image edge is padded with 0
            own = crop_8bit(image[y:y + size, x:x + size]) if levels == "crop" and patch.dtype == np.uint16 else None
            if own:
                png = np.zeros((size, size), np.uint8)
                png[:own[0].shape[0], :own[0].shape[1]] = own[0]
                low, high, how_levels = own[1], own[2], "crop"
            else:
                low, high, how_levels = item["low"], item["high"], "item"
                png = to_8bit(patch, low, high)
            write_image(os.path.join(out, item["split"], "images", name + ".png"), png)
            if patch.dtype == np.uint16:
                write_image(os.path.join(out, item["split"], "images_raw", name + ".tif"), patch)
            with open(os.path.join(out, item["split"], "labels", name + ".txt"), "w", encoding="utf-8") as fh:
                fh.write(yolo_lines(kept, size, size))
            rows.append(dict(name=name, split=item["split"], source=item["source"], item_id=key, how=how,
                             x=x, y=y, neuron=sum(b["cls"] == 0 for b in kept),
                             glia=sum(b["cls"] == 1 for b in kept), levels=how_levels, low=low, high=high,
                             source_path=item["source_path"]))
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(os.path.join(out, "manifest.csv"), index=False)
    return table


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session")
    p.add_argument("--out")
    p.add_argument("--report", action="store_true", help="only print the progress")
    p.add_argument("--patch", type=int, default=512)
    p.add_argument("--min-visible", type=float, default=0.3)
    p.add_argument("--levels", choices=LEVELS, default="crop",
                   help="8-bit scaling of 16-bit patches: own 0.1/99.9 percentiles (crop) or the item's "
                        "whole-slice low / high (item)")
    args = p.parse_args(argv)
    items = load_items(args.session)
    report(items, answers(args.session, items))
    if args.report:
        return 0
    if not args.out:
        p.error("--out is needed to export")
    table = export(args.session, args.out, args.patch, args.min_visible, args.levels)
    if len(table):
        print(table.groupby(["split", "how"])[["name", "neuron", "glia"]]
              .agg({"name": "size", "neuron": "sum", "glia": "sum"}).to_string())
    print(f"{len(table)} patches -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

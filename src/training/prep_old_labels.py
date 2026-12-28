"""Turn old training images (VER3) into a label session with corrected boxes.

--kind T:   the old T... images. Cells are small (soma ~10 px, fixed 20 px boxes on the soma
            only): enlarged 1.5x so somas match the user's own data.
--kind RG0: the old ...RG0... images. Somas already match the user's data (no enlargement),
            fixed 32 px boxes (some glia 20 px); glia are rarely labelled.
Every view was stored 8 times. This script

  1. keeps one image per view and channel (drops the _s, _GR, _GRs copies)
  2. enlarges the image by --scale (default per kind)
  3. neuron boxes: same centre, default size of the user's own labels
  4. glia boxes: grown to the whole tuft of processes (label_session.tuft_box)
  5. looks for missed cells: detections of the current model and bright tufts without a label
  6. queues only what is unreliable for review, plus a random audit of the automatic rest

  queue "review": some glia box is uncertain, glia are crowded, the model disagrees about a
                  class, or there is a possible missed cell
  queue "audit":  random sample of the images that passed (measures what the checks miss)
  queue "auto":   the rest; used as they are if the audit is good

The source folder (training/ and val/, each with images/ and labels/) is only read.

  python -m src.training.prep_old_labels --source Y:/Fengyi/MADM_training/Fengyi_trainingData/VER3 \
      --out Y:/Fengyi/MADM_training/label_sessions/T_x1.5
  python -m src.training.prep_old_labels --kind RG0 --source .../VER3 \
      --out Y:/Fengyi/MADM_training/label_sessions/RG0
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from src.training.label_session import (
    CLASSES, DEFAULT_SIDE, GLIA, ITEM_COLS, NEURON, centre, clip_box, find_tufts, flag_crowded,
    iou, make_box, noise_of, pre_path, read_image, same_cell, smooth, tuft_box, write_image,
    write_json)

# per kind: file name of one view and channel (no _s / _GR / _GRs), scale, old box side, id prefix
KINDS = {
    "T": dict(view=re.compile(r"^(T.*_0GR_\d+_\d+)_(ch[12])$"), scale=1.5, old_side=20.0, prefix="t",
              source="old_T"),
    "RG0": dict(view=re.compile(r"^(.*RG0(?:-\d+)?_\d+_\d+)_(ch[12])$"), scale=1.0, old_side=32.0,
                prefix="r", source="old_RG0"),
}
VIEW = KINDS["T"]["view"]
PATCH = 512


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_views(source: str, view: re.Pattern = VIEW) -> list[dict]:
    out = []
    for split in ("training", "val"):
        folder = os.path.join(source, split, "images")
        for name in sorted(os.listdir(folder)):
            match = view.match(os.path.splitext(name)[0])
            if match and name.lower().endswith(".png"):
                stem = os.path.splitext(name)[0]
                out.append(dict(stem=stem, view=match[1], ch=match[2], split=split,
                                image=os.path.join(folder, name),
                                label=os.path.join(source, split, "labels", stem + ".txt")))
    return out


def read_label(path: str, width: int, height: int) -> list[tuple]:
    """[(cls, x1, y1, x2, y2)] in pixels. A missing file is an error, an empty one is not."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cls, cx, cy, w, h = line.split()
                cx, w, cy, h = float(cx) * width, float(w) * width, float(cy) * height, float(h) * height
                out.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def true_centre(x1, y1, x2, y2, width, height, side) -> tuple[float, float]:
    """Centre of the fixed-size box before it was cut at the image border."""
    def axis(a, b, size):
        if b - a >= side - 1:
            return (a + b) / 2
        if a <= 1:
            return b - side / 2
        if b >= size - 1:
            return a + side / 2
        return (a + b) / 2
    return axis(x1, x2, width), axis(y1, y2, height)


def auto_boxes(big: np.ndarray, old: list, shape, scale: float, old_side: float) -> list[dict]:
    """The old labels as boxes on the enlarged image."""
    height, width = big.shape
    s = smooth(big)
    noise = noise_of(s)
    cells = []
    for cls, *xy in old:
        cx, cy = true_centre(*xy, shape[1], shape[0], old_side)
        cells.append((cls, cx * scale, cy * scale))
    boxes = []
    for i, (cls, x, y) in enumerate(cells):
        if cls == NEURON:
            half = DEFAULT_SIDE[NEURON] / 2
            box = make_box(x - half, y - half, x + half, y + half, NEURON)
        else:
            others = [(ox, oy) for j, (_, ox, oy) in enumerate(cells) if j != i]
            box, why = tuft_box(s, x, y, others, noise)
            box["flag"] = why
        box = clip_box(box, width, height)
        if box:
            boxes.append(box)
    flag_crowded(boxes)
    return boxes


# ── Model ───────────────────────────────────────────────────────────────────

def patch_starts(size: int) -> list[int]:
    if size <= PATCH:
        return [0]
    count = int(np.ceil(size / PATCH))
    return sorted({int(round(v)) for v in np.linspace(0, size - PATCH, count)})


def merge(dets: list[dict]) -> list[dict]:
    kept = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if not any(iou(d, k) > 0.4 for k in kept):
            kept.append(d)
    return kept


def predict_all(images: dict, model_path: str, conf: float, batch: int = 16) -> dict:
    """{item: detections} with the current model on 512 px patches of the enlarged images."""
    import torch
    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(model_path, task="detect")
    jobs = [(key, x, y) for key, im in images.items()
            for y in patch_starts(im.shape[0]) for x in patch_starts(im.shape[1])]
    found = {key: [] for key in images}
    for start in range(0, len(jobs), batch):
        part = jobs[start:start + batch]
        patches = [cv2.cvtColor(images[k][y:y + PATCH, x:x + PATCH], cv2.COLOR_GRAY2BGR) for k, x, y in part]
        for (key, x, y), res in zip(part, model.predict(patches, imgsz=PATCH, conf=conf, iou=0.3,
                                                        device=device, verbose=False)):
            for (x1, y1, x2, y2), score, cls in zip(res.boxes.xyxy.cpu().numpy(),
                                                    res.boxes.conf.cpu().numpy(),
                                                    res.boxes.cls.cpu().numpy()):
                found[key].append(make_box(x1 + x, y1 + y, x2 + x, y2 + y, cls, score=round(float(score), 3)))
        if start // batch % 20 == 0:
            log(f"  model {start}/{len(jobs)} patches")
    return {key: merge(dets) for key, dets in found.items()}


def check_against_model(boxes: list, dets: list, conf_glia: float, conf_neuron: float,
                        conf_class: float) -> list[dict]:
    """Suspects from detections without a label; flags boxes whose class the model disputes."""
    suspects = []
    for d in dets:
        hits = [b for b in boxes if same_cell(d, b)]
        if not hits:
            if d["score"] >= (conf_glia if d["cls"] == GLIA else conf_neuron):
                suspects.append(dict(d, why="model"))
            continue
        best = max(hits, key=lambda b: iou(d, b))
        if (all(b["cls"] != d["cls"] for b in hits) and d["score"] >= conf_class
                and not any(o["cls"] == best["cls"] and same_cell(o, best) and o["score"] >= d["score"]
                            for o in dets)):
            best["flag"] = best["flag"] or "class?"
    return suspects


# ── Main ────────────────────────────────────────────────────────────────────

def reasons_of(boxes: list, suspects: list) -> list[str]:
    out = Counter(b["flag"] for b in boxes if b["flag"])
    for s in suspects:
        out[f"missed_{CLASSES[s['cls']]}_{s['why']}"] += 1
    return [f"{k}:{v}" for k, v in sorted(out.items())]


def assign_queues(rows: list[dict], audit: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    clean = [r for r in rows if not r["reasons"]]
    picked = set(rng.permutation(len(clean))[:audit].tolist())
    for i, r in enumerate(clean):
        r["queue"] = "audit" if i in picked else "auto"
    for r in rows:
        if r["reasons"]:
            r["queue"] = "review"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=sorted(KINDS), default="T")
    p.add_argument("--scale", type=float, help="default: per kind")
    p.add_argument("--old-side", type=float, help="fixed box side of the old labels; default: per kind")
    p.add_argument("--model", default="models/train6_1009best.pt")
    p.add_argument("--conf-glia", type=float, default=0.25)
    p.add_argument("--conf-neuron", type=float, default=0.4)
    p.add_argument("--conf-class", type=float, default=0.5)
    p.add_argument("--audit", type=int, default=50)
    p.add_argument("--limit", type=int, default=None, help="only the first N views (test)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=20261221)
    args = p.parse_args(argv)
    kind = KINDS[args.kind]
    args.scale = kind["scale"] if args.scale is None else args.scale
    args.old_side = kind["old_side"] if args.old_side is None else args.old_side
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if os.path.exists(os.path.join(args.out, "items.csv")):
        log(f"{args.out} already holds a session; choose another --out")
        return 1
    cv2.setNumThreads(2)
    kind = KINDS[args.kind]
    views = find_views(args.source, kind["view"])[:args.limit]
    log(f"{len(views)} images after dropping the copies")

    def load(v):
        image = read_image(v["image"])
        old = read_label(v["label"], image.shape[1], image.shape[0])
        big = image if args.scale == 1 else cv2.resize(image, None, fx=args.scale, fy=args.scale,
                                                       interpolation=cv2.INTER_CUBIC)
        return v["stem"], big, old, auto_boxes(big, old, image.shape, args.scale, args.old_side)

    with ThreadPoolExecutor(args.workers) as pool:
        loaded = list(pool.map(load, views))
    images = {stem: big for stem, big, _, _ in loaded}
    log("running the current model")
    dets = predict_all(images, args.model, min(args.conf_glia, args.conf_neuron))

    for sub in ("images", "pre", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    ids = {v["stem"]: f"{kind['prefix']}{i + 1:04d}" for i, v in enumerate(views)}
    by_view = {(v["view"], v["ch"]): v["stem"] for v in views}
    rows, counts = [], Counter()

    def finish(pair):
        v, (stem, big, old, boxes) = pair
        suspects = check_against_model(boxes, dets[stem], args.conf_glia, args.conf_neuron, args.conf_class)
        suspects += [dict(b, why="tuft") for b in find_tufts(smooth(big), boxes + suspects)]
        item = ids[stem]
        write_image(os.path.join(args.out, "images", f"{item}.png"), big)
        write_json(pre_path(args.out, item), dict(boxes=boxes, suspects=suspects))
        other = by_view.get((v["view"], "ch2" if v["ch"] == "ch1" else "ch1"))
        why = reasons_of(boxes, suspects)
        return dict(item_id=item, source=kind["source"], split="training", queue="",
                    priority=sum(bool(b["flag"]) for b in boxes) + len(suspects),
                    reasons=";".join(why), image=f"images/{item}.png", stack="", stack_center="",
                    other=f"images/{ids[other]}.png" if other else "", low=0, high=255,
                    source_path=v["image"].replace("\\", "/")), len(old), boxes, suspects

    with ThreadPoolExecutor(args.workers) as pool:
        for row, n_old, boxes, suspects in pool.map(finish, zip(views, loaded)):
            rows.append(row)
            counts["old boxes"] += n_old
            counts["boxes"] += len(boxes)
            counts["glia"] += sum(b["cls"] == GLIA for b in boxes)
            counts["glia reliable"] += sum(b["cls"] == GLIA and not b["flag"] for b in boxes)
            counts["suspects"] += len(suspects)
    assign_queues(rows, args.audit, args.seed)
    write_json(os.path.join(args.out, "meta.json"),
               dict(script="prep_old_labels", args=vars(args), created=time.strftime("%Y-%m-%dT%H:%M:%S")))
    table = pd.DataFrame(rows)[ITEM_COLS]
    table.to_csv(os.path.join(args.out, "items.csv"), index=False)   # last: marks a complete session
    log(f"{dict(counts)}")
    print(table["queue"].value_counts().to_string())
    why = Counter(k.split(":")[0] for r in rows for k in r["reasons"].split(";") if k)
    print("images per reason:", dict(why))
    return 0


if __name__ == "__main__":
    sys.exit(main())

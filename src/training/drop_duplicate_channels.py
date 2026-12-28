"""Leave out one of the two channel images of a view when both show the same cells.

  python -m src.training.drop_duplicate_channels Y:/Fengyi/MADM_training/label_sessions/T_x1.5 [--apply]

Each old `T…` view has a ch1 and a ch2 image. Cells seen in both channels (yellow in MADM) make
the two images look like a sharp and a blurred copy, with the same boxes. When the two images
correlate (>= --min-corr) and share most boxes (>= --min-same of all distinct boxes), only one is
kept: the one already answered, else the one with more boxes, else the sharper one. The other
goes to queue "duplicate" (reasons gets "same_as:<kept id>"): the UI does not open it and the
export leaves it out, even if it was answered. Images, pre/ and labels/ are not touched; the old
items.csv is kept as items_before_dedup.csv. Without --apply it only reports.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.training.label_session import ITEM_COLS, iou, label_path, load_items, pre_path, read_image, read_json

DUPLICATE = "duplicate"
MATCH_IOU = 0.3


def matched(boxes: list, others: list) -> int:
    return sum(any(iou(b, o) > MATCH_IOU for o in others) for b in boxes)


def same_share(a: list, b: list) -> float:
    """Boxes found in both images, as a share of all distinct boxes (1 when neither has any)."""
    both = min(matched(a, b), matched(b, a))
    union = len(a) + len(b) - both
    return both / union if union else 1.0


def sharpness(image: np.ndarray) -> float:
    x = image.astype(float)
    low, high = np.percentile(x, [1, 99.9])
    x = (x - low) / max(high - low, 1.0)
    return float(np.std(ndi.laplace(ndi.gaussian_filter(x, 1))))


def keep_first(a: dict, b: dict) -> tuple[dict, dict]:
    """(kept, dropped): answered first, then more boxes, then sharper."""
    rank = lambda x: (x["answered"], len(x["boxes"]), x["sharp"])
    return (a, b) if rank(a) >= rank(b) else (b, a)


def _side(session: str, row: dict) -> dict:
    path = label_path(session, row["item_id"])
    saved = read_json(path) if os.path.isfile(path) else None
    answered = bool(saved) and saved["status"] in ("correct", "edited")
    boxes = saved["boxes"] if answered else read_json(pre_path(session, row["item_id"]))["boxes"]
    image = read_image(os.path.join(session, row["image"]))
    return dict(item_id=row["item_id"], queue=row["queue"], status=saved["status"] if saved else "",
                answered=answered, boxes=boxes, image=image)


def compare(session: str, pair: list) -> dict:
    a, b = (_side(session, row) for row in pair)
    corr = float(np.corrcoef(a["image"].astype(float).ravel(), b["image"].astype(float).ravel())[0, 1])
    for side in (a, b):
        side["sharp"] = sharpness(side.pop("image"))
    kept, dropped = keep_first(a, b)
    only = len(dropped["boxes"]) - matched(dropped["boxes"], kept["boxes"])
    return dict(corr=corr, same=same_share(a["boxes"], b["boxes"]), kept=kept, dropped=dropped, only=only)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--min-corr", type=float, default=0.7)
    p.add_argument("--min-same", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--apply", action="store_true", help="write items.csv (default: report only)")
    args = p.parse_args(argv)

    items = load_items(args.session)
    if (items["queue"] == DUPLICATE).any():
        raise SystemExit("This session was already deduplicated (see items_before_dedup.csv).")
    view = items["source_path"].str.replace(r"_ch[12]\.png$", "", regex=True)
    pairs = [g.to_dict("records") for _, g in items.groupby(view) if len(g) == 2]
    with ThreadPoolExecutor(args.workers) as pool:
        views = list(pool.map(lambda pair: compare(args.session, pair), pairs))
    hits = [v for v in views if v["corr"] >= args.min_corr and v["same"] >= args.min_same]
    dropped = [v["dropped"] for v in hits]
    open_ = lambda x: x["queue"] in ("review", "audit") and not x["status"]
    print(f"{len(pairs)} views with two channels; {len(hits)} look the same "
          f"(corr >= {args.min_corr}, same boxes >= {args.min_same:.0%})")
    print("dropped by queue:", pd.Series([x["queue"] for x in dropped]).value_counts().to_dict())
    print(f"still to review: {sum(open_(x) for v in views for x in (v['kept'], v['dropped']))} -> "
          f"{sum(open_(x) for v in views for x in (v['kept'], v['dropped'])) - sum(map(open_, dropped))}")
    print(f"dropped images already answered: {sum(x['answered'] for x in dropped)}; "
          f"cells only in a dropped image: {sum(v['only'] for v in hits)}")
    if not args.apply:
        print("report only; add --apply to write items.csv")
        return 0
    new = items.copy()
    kept_of = {v["dropped"]["item_id"]: v["kept"]["item_id"] for v in hits}
    hit = new["item_id"].isin(kept_of)
    new.loc[hit, "queue"] = DUPLICATE
    new.loc[hit, "reasons"] = [";".join(filter(None, (r, f"same_as:{kept_of[i]}")))
                               for r, i in zip(new.loc[hit, "reasons"], new.loc[hit, "item_id"])]
    items[ITEM_COLS].to_csv(os.path.join(args.session, "items_before_dedup.csv"), index=False)
    tmp = os.path.join(args.session, "items.csv.tmp")
    new[ITEM_COLS].to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(args.session, "items.csv"))
    print(f"wrote items.csv: {int(hit.sum())} images moved to queue '{DUPLICATE}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())

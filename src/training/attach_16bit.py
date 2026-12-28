"""Replace the 8-bit images of an old-label session by the 16-bit originals. Boxes do not change.

The originals are two-channel crops named like the PNGs without _ch1 / _ch2 (tiff_split:
train/ and val/ with images/; TIFF channel 0 = ch1, 1 = ch2). Every image is compared with its
PNG first and nothing is switched when one does not match. With --allow-missing, images that
have no original keep their PNG (8-bit) and the others are switched. The PNGs stay; items_8bit.csv keeps
the old table. low / high become the 0.1 / 99.9 percentiles of the crop.

  python -m src.training.attach_16bit Y:/Fengyi/MADM_training/label_sessions/T_x1.5 \
      --tiffs J:/Data_compression_study/tiff_split
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from src.training.label_session import ITEM_COLS, load_items, read_image, read_json, write_image

NAME = re.compile(r"^(.*)_ch([12])$")


def find_tiffs(root: str) -> dict:
    out = {}
    for split in ("train", "val"):
        folder = os.path.join(root, split, "images")
        for name in os.listdir(folder):
            stem, ext = os.path.splitext(name)
            if ext.lower() in (".tif", ".tiff"):
                out[stem] = os.path.join(folder, name)
    return out


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if a.size > 500 and a.std() > 0 and b.std() > 0 else -1.0


def match_score(png: np.ndarray, raw: np.ndarray) -> float:
    """Best of three correlations, for a PNG that is a stretched and clipped copy of raw.

    Rank correlation fails on large areas clipped to one level (black background), the
    plain correlation fails when a few very bright cells dominate it.
    """
    a, b = png.ravel()[::7], raw.ravel()[::7]
    inside = (a > 0) & (a < 255)
    rank = lambda v: pd.Series(v).rank().to_numpy()
    return max(correlation(rank(a), rank(b)), correlation(rank(a[inside]), rank(b[inside])),
               correlation(a[inside].astype(float), b[inside].astype(float)))


def level_spread(png: np.ndarray, raw: np.ndarray) -> float:
    """Spread of raw inside one PNG level, relative to all of raw: ~0 for the PNG's own source,
    even when both channels look alike and correlate with it equally well."""
    raw = raw.astype(np.float64)
    groups = pd.Series(raw.ravel()).groupby(png.ravel())
    sizes, stds = groups.size(), groups.std()
    use = (sizes > 50) & (sizes.index > 0) & (sizes.index < 255)
    return float(stds[use].mean() / max(raw.std(), 1e-9)) if use.any() else 1.0


def main(argv=None) -> int:
    import tifffile
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session")
    p.add_argument("--tiffs", required=True)
    p.add_argument("--min-score", type=float, default=0.95)
    p.add_argument("--allow-missing", action="store_true", help="keep the PNG where there is no original")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    items = load_items(args.session)
    backup = os.path.join(args.session, "items_8bit.csv")
    if os.path.exists(backup):
        print("this session already uses the 16-bit images")
        return 1
    scale = float(read_json(os.path.join(args.session, "meta.json"))["args"]["scale"])
    tiffs = find_tiffs(args.tiffs)

    def convert(item):
        stem = os.path.splitext(os.path.basename(item["source_path"]))[0]
        match = NAME.match(stem)
        path = tiffs.get(match[1]) if match else None
        if path is None:
            return item["item_id"], "missing"
        both = tifffile.imread(path)
        channel = int(match[2]) - 1
        raw = both[..., channel]
        png = read_image(item["source_path"])
        if raw.shape != png.shape or raw.dtype != np.uint16:
            return item["item_id"], None
        score = match_score(png, raw)
        if level_spread(png, both[..., 1 - channel]) <= level_spread(png, raw):
            return item["item_id"], None   # looks like the other channel
        big = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        write_image(os.path.join(args.session, "images", f"{item['item_id']}.tif"), big)
        low, high = np.percentile(raw, (0.1, 99.9))
        return item["item_id"], (score, round(float(low), 1), round(float(max(high, low + 1)), 1))

    with ThreadPoolExecutor(args.workers) as pool:
        done = dict(pool.map(convert, items.to_dict("records")))
    missing = [k for k, v in done.items() if v == "missing"]
    if missing:
        print(f"{len(missing)} images have no original" + (": they keep their PNG" if args.allow_missing else ""))
    if not args.allow_missing:
        missing = []
    done = {k: (None if v == "missing" else v) for k, v in done.items() if k not in missing}
    bad = [k for k, v in done.items() if v is None or v[0] < args.min_score]
    scores = [v[0] for v in done.values() if v] or [float("nan")]
    print(f"{len(done) - len(bad)} of {len(done)} match; score min {min(scores):.3f}, median {np.median(scores):.4f}")
    if bad:
        print("not switched, these do not match:", [(k, done[k]) for k in bad[:10]])
        return 1
    to_tif = lambda name: re.sub(r"\.png$", ".tif", name)
    new = items.copy()
    switched = new["item_id"].isin(done)
    new.loc[switched, "image"] = new.loc[switched, "image"].map(to_tif)
    has_tif = {os.path.basename(p) for p in new.loc[switched, "image"]}
    new["other"] = [to_tif(o) if o and os.path.basename(to_tif(o)) in has_tif else o for o in new["other"]]
    new.loc[switched, "low"] = [done[i][1] for i in new.loc[switched, "item_id"]]
    new.loc[switched, "high"] = [done[i][2] for i in new.loc[switched, "item_id"]]
    items[ITEM_COLS].to_csv(backup, index=False)
    tmp = os.path.join(args.session, "items.csv.tmp")
    new[ITEM_COLS].to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(args.session, "items.csv"))
    print("switched to the 16-bit images")
    return 0


if __name__ == "__main__":
    sys.exit(main())

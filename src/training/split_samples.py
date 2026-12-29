"""Train / val split of a YOLO data version by whole sample (brain).

Writes <version>/split.csv (file, folder, source, sample, tile, split). No image or label is moved:
"folder" is where the image is now (training or val), "split" is how it is used. Every image is used.
Old P30 images (old_T, old_RG0) have no sample here and always go to train.

  python -m src.training.split_samples <Fengyi_trainingData>/VER4 <Fengyi_trainingData>/VER5 \
      --sessions <MADM_training>/label_sessions
"""
from __future__ import annotations

import argparse
import os
import re

import pandas as pd

VAL_SAMPLES = ("TSC_FF11", "TSC10", "EGFR_t4", "EGFR_t10")

# Tiles the user labelled before the hard-example sessions (their file names only give the tile).
TILE_SAMPLE = {
    "451400_295400": "EGFR_batch4_sample4", "451400_318000": "EGFR_batch4_sample4",
    "435100_325000": "EGFR_batch4_sample5", "446500_313700": "EGFR_batch4_sample5",
    "469100_325000": "EGFR_batch4_sample5",
    "340300_317300": "tsc11", "362900_328600": "tsc11",
    "333400_364200": "EGFR_t10", "344800_375500": "EGFR_t10", "367400_364200": "EGFR_t10",
    "378700_364200": "EGFR_t10",
    "337500_349900": "EGFR_t4", "337500_361200": "EGFR_t4", "360100_372500": "EGFR_t4",
    "350700_330400": "EGFR_t70", "362000_330400": "EGFR_t70", "328100_353000": "EGFR_t70",
    "339400_341700": "EGFR_t70", "339400_364300": "EGFR_t70", "350700_353000": "EGFR_t70",
    "362000_353000": "EGFR_t70",
    "348900_355200": "TSC8", "348900_366600": "TSC8", "360200_366600": "TSC8",
    "345100_383200": "TSC10",
}


def split_table(manifest: pd.DataFrame, hard_items: dict[tuple[str, str], tuple[str, str]]) -> pd.DataFrame:
    """hard_items: (session, item_id) -> (sample, tile). An image of unknown origin is an error."""
    rows = []
    for r in manifest.itertuples():
        sample = tile = ""
        if r.source.startswith("hardmine"):
            session, item = r.file.split("_")[:2]
            sample, tile = hard_items[session, item]
        elif not r.source.startswith("old_"):
            tile = re.search(r"\d{6}_\d{6}", r.file).group()
            sample = TILE_SAMPLE[tile]
        rows.append((r.file, r.split, r.source, sample, tile, "val" if sample in VAL_SAMPLES else "train"))
    return pd.DataFrame(rows, columns=["file", "folder", "source", "sample", "tile", "split"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--sessions", required=True, help="folder with hardmine1_items.csv and hardmine2_items.csv")
    a = ap.parse_args()
    hard = {}
    for n in (1, 2):
        items = pd.read_csv(os.path.join(a.sessions, f"hardmine{n}_items.csv"))
        hard.update({(f"hardmine0{n}", i.item_id): (i.sample, i.tile) for i in items.itertuples()})
    for v in a.versions:
        manifest = pd.read_csv(os.path.join(v, "manifest.csv"))
        table = split_table(manifest, hard)
        table.to_csv(os.path.join(v, "split.csv"), index=False)
        print(v)
        print(table.merge(manifest[["file", "neuron", "glia"]], on="file")
              .groupby("split").agg(images=("file", "size"), neuron=("neuron", "sum"), glia=("glia", "sum")))


if __name__ == "__main__":
    main()

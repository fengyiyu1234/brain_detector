"""Hard-example label session: 512 px 16-bit crops of mined candidates (mine_candidates.py)
plus 3 layers above and below for viewing.

  python -m src.training.prep_hardmine --candidates X:/Fengyi/TSC/hardmine/01_candidates \
      X:/Fengyi/TSC/hardmine/02_candidates --out F:/Fengyi/label_sessions/hardmine_01 \
      --per-stratum 9 --random 5

The raw data is only read. Each candidate is cut from the raw slice YOLO saw: the layer and
exposure of its best detection (a fused GFP detection -> the winning exposure's raw
detection), in raw tile coordinates (no Stage 2.5 shift), so the crop is exactly a piece of
a YOLO input. The image is saved as raw 16-bit values (no rescaling); low / high are that whole
slice's 0.1 / 99.9 percentiles on a [::4, ::4] sample, as inference normalises it, and are
used only for the export to 8-bit PNG (and the UI's "Full range" display).

Pre-boxes: every detection Stage 2 kept on that slice and exposure (2_2d_filtered, raw
coordinates) that lies at least --min-visible inside the crop, red (not checked); the
candidate's own detection is orange and always included. The user deletes and fixes them;
boxes left alone are saved as they are.

Selection per sample: --per-stratum candidates of each glia stratum (GLIA_STRATA) and --random
random controls, drawn at random (--seed). Candidates on the same slice that fit one crop share it.
Order of the session: glia strata first, samples interleaved; random controls last.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import tifffile

from src.training.label_session import ITEM_COLS, clip_box, make_box, write_json
from src.validation.atlas import to_local
from src.validation.sample_blocks import StackIndex
from src.validation.sample_coloc import read_rows

GLIA_STRATA = ("dn_glia", "glia_minority", "mixed_class", "glia_ate_neuron", "tile_conflict")
CLASS_ID = {"neuron": 0, "glia": 1}
TARGET_FLAG = "hard example"   # label_app.TARGET_FLAG


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(__file__)).stdout.strip()
    except OSError:
        return ""


def select(cands: pd.DataFrame, per_stratum: int, n_random: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    picked = []
    for sample, part in cands.groupby("sample", sort=True):
        for rank, stratum in enumerate(GLIA_STRATA + ("random",)):
            pool = part[part["stratum"] == stratum]
            n = min(n_random if stratum == "random" else per_stratum, len(pool))
            take = pool.iloc[rng.permutation(len(pool))[:n]].copy()
            take["rank"] = rank if stratum != "random" else 99
            take["within"] = np.arange(n)
            picked.append(take)
    out = pd.concat(picked)
    # glia strata first; inside, samples take turns (k-th of every sample, then the k+1-th)
    return out.sort_values(["rank", "within", "sample"], kind="stable").reset_index(drop=True)


class Sample:
    """Paths and per-tile tables of one sample's result directory."""

    def __init__(self, result_dir: str):
        self.result_dir = to_local(result_dir)
        with open(os.path.join(self.result_dir, "runtime_config.json"), encoding="utf-8") as fh:
            config = json.load(fh)
        self.dirs = {}   # raw channel id -> image folder
        for route in config["channels_routing"]:
            self.dirs[route["id"]] = to_local(config["paths"][route["dir_key"]])
            if route.get("double_exposure"):
                self.dirs[route["second_intensity_id"]] = to_local(config["paths"][route["second_intensity_dir_key"]])
        self.second = {r["id"]: r["second_intensity_id"] for r in config["channels_routing"] if r.get("double_exposure")}
        self._stacks, self._tables = {}, {}

    def table(self, stage: str, tile: str, ch: str) -> pd.DataFrame:
        key = (stage, tile, ch)
        if key not in self._tables:
            path = os.path.join(self.result_dir, stage, f"{tile}_{ch}_result.csv")
            self._tables[key] = pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame()
        return self._tables[key]

    def tile_files(self, ch: str, tile: str, source_image: str) -> list[str]:
        """Sorted slice files of the tile. The folder is found from the detection's source path
        (its part below the channel folder's name, e.g. 640nm/299000/299000_355900/); only when
        that fails is the whole channel folder scanned (slow on network drives)."""
        key = (ch, tile)
        if key not in self._stacks:
            root = self.dirs[ch].rstrip("/\\")
            parts = str(source_image).replace("\\", "/").split("/")
            name = os.path.basename(root)
            folder = None
            if name in parts:
                k = len(parts) - 1 - parts[::-1].index(name)
                candidate = os.path.join(root, *parts[k + 1:-1])
                if os.path.isdir(candidate):
                    folder = candidate
            if folder is None:
                files = StackIndex(root).files(tile)
            else:
                files = [os.path.join(folder, f) for f in
                         sorted(f for f in os.listdir(folder) if f.lower().endswith((".tif", ".tiff")))]
            self._stacks[key] = files
        return self._stacks[key]

    def raw_detection(self, cand) -> tuple[str, pd.Series]:
        """(raw channel id, row of 1_2d_raw) of the candidate's best detection."""
        det, tile, ch = cand["best_detection_id"], cand["tile_name"], cand["channel"]
        if det.startswith("fused2d:"):
            fused = self.table("3_2d_aligned_fusion", tile, ch)
            det = fused.loc[fused["detection_id"] == det, "winner_detection_id"].iloc[0]
        for raw_ch in (ch, self.second.get(ch)):
            if raw_ch is None:
                continue
            raw = self.table("1_2d_raw", tile, raw_ch)
            hit = raw[raw["detection_id"] == det] if len(raw) else raw
            if len(hit):
                return raw_ch, hit.iloc[0]
        raise KeyError(f"{cand['cand_id']}: raw detection {det} not found")


def place(cx: float, cy: float, width: int, height: int, size: int) -> tuple[int, int]:
    """Top-left corner of a size x size window centred on the cell, kept inside the image."""
    x0 = int(round(cx - size / 2))
    y0 = int(round(cy - size / 2))
    return int(np.clip(x0, 0, max(width - size, 0))), int(np.clip(y0, 0, max(height - size, 0)))


def visible(box: dict, x0: int, y0: int, size: int) -> float:
    cut = clip_box(dict(box, x1=box["x1"] - x0, x2=box["x2"] - x0, y1=box["y1"] - y0, y2=box["y2"] - y0), size, size)
    whole = max((box["x2"] - box["x1"]) * (box["y2"] - box["y1"]), 1e-9)
    return ((cut["x2"] - cut["x1"]) * (cut["y2"] - cut["y1"]) / whole) if cut else 0.0


def crop_boxes(dets: pd.DataFrame, targets: dict, x0: int, y0: int, size: int, min_visible: float) -> list:
    """targets: detection_id -> flag text. Model boxes in crop coordinates."""
    out = []
    for d in dets.to_dict("records"):
        box = make_box(d["x1"], d["y1"], d["x2"], d["y2"], CLASS_ID[d["cls"]])
        if d["detection_id"] not in targets and visible(box, x0, y0, size) < min_visible:
            continue
        cut = clip_box(dict(box, x1=box["x1"] - x0, x2=box["x2"] - x0, y1=box["y1"] - y0, y2=box["y2"] - y0), size, size)
        if cut:
            out.append(make_box(cut["x1"], cut["y1"], cut["x2"], cut["y2"], box["cls"],
                                targets.get(d["detection_id"], "model box")))
    return out


def slice_levels(path: str) -> tuple[float, float]:
    """0.1 / 99.9 percentiles of the whole slice on a [::4, ::4] sample (normalize_for_detection)."""
    with open(path, "rb") as fh:
        plane = tifffile.imread(fh)
    plane = plane[..., 0] if plane.ndim == 3 else plane
    sample = plane[::4, ::4]
    return float(np.percentile(sample, 0.1)), float(np.percentile(sample, 99.9))


def plan_crops(chosen: pd.DataFrame, samples: dict, size: int) -> list[dict]:
    """One crop per candidate, except that candidates on the same slice that fit one crop share it."""
    crops = []
    by_slice = {}
    for cand in chosen.to_dict("records"):
        s = samples[cand["sample"]]
        raw_ch, det = s.raw_detection(cand)
        files = s.tile_files(raw_ch, cand["tile_name"], det["source_image"])
        names = [os.path.basename(f) for f in files]
        name = str(det["source_image"]).replace("\\", "/").split("/")[-1]
        index = names.index(name)
        cx, cy = (det["x1"] + det["x2"]) / 2, (det["y1"] + det["y2"]) / 2
        key = (cand["sample"], raw_ch, cand["tile_name"], index)
        flag = f"{TARGET_FLAG} ({cand['stratum']})"
        shared = next((c for c in by_slice.get(key, [])
                       if c["x0"] + 48 <= cx <= c["x0"] + size - 48 and c["y0"] + 48 <= cy <= c["y0"] + size - 48), None)
        if shared:
            shared["targets"][det["detection_id"]] = flag
            shared["cands"].append(cand)
            continue
        with open(files[index], "rb") as fh, tifffile.TiffFile(fh) as tif:
            height, width = tif.pages[0].shape[:2]
        x0, y0 = place(cx, cy, width, height, size)
        crop = dict(key=key, sample=cand["sample"], raw_ch=raw_ch, tile=cand["tile_name"], index=index,
                    files=files, x0=x0, y0=y0, targets={det["detection_id"]: flag}, cands=[cand],
                    slice_name=det["raw_slice_name"])
        by_slice.setdefault(key, []).append(crop)
        crops.append(crop)
    return crops


def make_item(k: int, crop: dict, samples: dict, out: str, size: int, layers: int, min_visible: float) -> dict:
    item_id = f"k{k:04d}"
    files, index = crop["files"], crop["index"]
    lo, hi = max(index - layers, 0), min(index + layers, len(files) - 1)
    planes = [read_rows(files[i], crop["y0"], crop["y0"] + size, crop["x0"], crop["x0"] + size)
              for i in range(lo, hi + 1)]
    stack = np.stack(planes)
    centre = index - lo
    low, high = slice_levels(files[index])
    tifffile.imwrite(os.path.join(out, "images", f"{item_id}.tif"), stack[centre])
    tifffile.imwrite(os.path.join(out, "stacks", f"{item_id}.tif"), stack)
    s = samples[crop["sample"]]
    dets = s.table("2_2d_filtered", crop["tile"], crop["raw_ch"])
    dets = dets[dets["raw_slice_name"] == crop["slice_name"]] if len(dets) else dets
    raw = s.table("1_2d_raw", crop["tile"], crop["raw_ch"])
    missing = raw[raw["detection_id"].isin(set(crop["targets"]) - set(dets.get("detection_id", [])))]
    dets = pd.concat([dets, missing]).rename(columns={"class": "cls"}).drop_duplicates("detection_id")
    boxes = crop_boxes(dets, crop["targets"], crop["x0"], crop["y0"], size, min_visible)
    write_json(os.path.join(out, "pre", f"{item_id}.json"), dict(boxes=boxes, suspects=[]))
    cands = crop["cands"]
    reasons = "; ".join(f"{c['stratum']} ({c['flags']})" if isinstance(c["flags"], str) and c["flags"] else c["stratum"]
                        for c in cands)
    return dict(item_id=item_id, source="hardmine", split="training", queue="review",
                priority=int(cands[0]["rank"]), reasons=f"{crop['sample']} {cands[0]['channel']}: {reasons}",
                image=f"images/{item_id}.tif", stack=f"stacks/{item_id}.tif", stack_center=centre, other="",
                low=round(low, 1), high=round(high, 1), source_path=files[index].replace("\\", "/"),
                sample=crop["sample"], raw_channel=crop["raw_ch"], tile=crop["tile"], x0=crop["x0"], y0=crop["y0"],
                cand_ids=";".join(c["cand_id"] for c in cands), strata=";".join(c["stratum"] for c in cands),
                layers=f"{lo - index:+d}..{hi - index:+d}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--candidates", nargs="+", required=True, help="mine_candidates output folders")
    p.add_argument("--out", required=True)
    p.add_argument("--per-stratum", type=int, default=9)
    p.add_argument("--random", type=int, default=5)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--layers", type=int, default=3, help="layers above and below to load for viewing")
    p.add_argument("--min-visible", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="only the first N candidates (test)")
    args = p.parse_args(argv)
    if os.path.exists(os.path.join(args.out, "items.csv")):
        raise SystemExit(f"{args.out} already holds a session")
    for sub in ("images", "stacks", "pre", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    t0 = time.time()
    cands = pd.concat([pd.read_csv(os.path.join(c, "candidates.csv")) for c in args.candidates], ignore_index=True)
    chosen = select(cands, args.per_stratum, args.random, args.seed)
    if args.limit:
        chosen = chosen.iloc[:args.limit]
    samples = {s: Sample(d) for s, d in chosen.groupby("sample")["result_dir"].first().items()}
    crops = plan_crops(chosen, samples, args.size)
    print(f"{len(chosen)} candidates -> {len(crops)} crops")
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda kc: make_item(kc[0] + 1, kc[1], samples, args.out, args.size, args.layers,
                                                  args.min_visible), enumerate(crops)))
    items = pd.DataFrame(rows)
    items[ITEM_COLS + [c for c in items.columns if c not in ITEM_COLS]].to_csv(
        os.path.join(args.out, "items.csv"), index=False)
    write_json(os.path.join(args.out, "meta.json"), dict(
        script="prep_hardmine", args=vars(args), created=time.strftime("%Y-%m-%dT%H:%M:%S"), git=git_commit(),
        order="items", auto_contrast=False, use_auto=False,
        note="images are raw 16-bit (not rescaled); low/high = whole-slice 0.1/99.9 percentiles as inference "
             "normalises, used only for the 8-bit export and the Full range display"))
    print(items.groupby(["sample"]).size().to_string())
    print(f"{len(items)} items -> {args.out} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

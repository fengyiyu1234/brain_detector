"""Step 1 of the 3D ground-truth workflow: sample review blocks from one sample.

For each MADM (soma) channel, picks ``--n-blocks`` blocks (default 5 of
256 x 256 px x 12 layers) inside the non-overlapping core of the tiles, among
blocks that contain tissue (judged from a nuclear channel). MADM labelling is
sparse, so blocks are drawn from two strata: blocks with at least one track of the
channel (default 4, one per depth bin, random within the bin) and blocks with none
(default 1, to check for cells missed where nothing was detected). Stratum sizes
are stored so metrics can be weighted back to the whole sample. Each block is exported with the
channel's own raw image crop and its Stage 3 tracks mapped back to that raw tile
(via detection ids), so neither channel alignment nor stitching enters the review.

    python -m src.validation.sample_blocks --config config/TSC2/config_TSC_FF6.json

Region mode (only blocks with >= --min-region-frac of their volume in a brain region,
from a Registration_ants run; see src/validation/atlas.py for the coordinates):

    python -m src.validation.sample_blocks --config config/TSC2/config_TSC_FF6.json \
        --registration X:/Fengyi/TSC/registration_results/TSC_FF6/DeMBA_P5_narrow_patch_fix \
        --regions CTXpl --exclude-regions 507 151 1016

Then review on a PC:  python -m src.validation.review_app <session folder>
and score:            python -m src.validation.confusion <session folder> [...]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config.loader import load_config, require_resolved_result_dir
from src.validation.atlas import (Ontology, RegionSpec, RegistrationRun, localize_config_paths,
                                  region_fraction)
from src.validation.common import (TRACK_COLUMNS, base_class, now_iso, write_json, write_rows)

DEFAULT_ONTOLOGY = "Y:/Fengyi/Registration_ants/atlas/DeMBA/CCF_v3_ontology.json"

IMAGE_EXT = (".tif", ".tiff")


# ── Raw tile stacks ─────────────────────────────────────────────────────────

class StackIndex:
    """Leaf tile directories under one channel directory, and their sorted slice lists."""

    def __init__(self, channel_dir: str):
        self.channel_dir = channel_dir
        self.dirs = {}
        for root, dirs, files in os.walk(channel_dir):
            if not dirs and any(f.lower().endswith(IMAGE_EXT) for f in files):
                self.dirs[os.path.basename(root)] = root
        self._files = {}

    def files(self, tile: str) -> list[str]:
        if tile not in self._files:
            if tile not in self.dirs:
                raise FileNotFoundError(f"No image folder for tile {tile} under {self.channel_dir}")
            folder = self.dirs[tile]
            self._files[tile] = [os.path.join(folder, f) for f in
                                 sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))]
        return self._files[tile]

    def slice_index(self, tile: str, source_image: pd.Series, raw_z: pd.Series) -> np.ndarray:
        """Stack index of each detection: by file name, else raw_z minus the tile's z base."""
        position = {os.path.basename(p): i for i, p in enumerate(self.files(tile))}
        names = source_image.astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-1]
        index = names.map(position)
        known = index.notna()
        if not known.any():
            raise ValueError(f"Tile {tile}: no detection's source image is in {self.dirs[tile]}")
        offsets = (raw_z[known] - index[known]).astype(int)
        if offsets.nunique() != 1:
            raise ValueError(f"Tile {tile}: raw_z and file order disagree ({offsets.unique()[:5]})")
        return np.where(known, index, raw_z - offsets.iloc[0]).astype(int)


def _tile_shape(stacks: StackIndex, tile: str) -> tuple[int, int, int]:
    files = stacks.files(tile)
    with tifffile.TiffFile(files[0]) as tif:
        height, width = tif.pages[0].shape[:2]
    return len(files), height, width


# ── Pipeline outputs ────────────────────────────────────────────────────────

def _read(path: str, columns) -> pd.DataFrame | None:
    if not os.path.isfile(path):
        return None
    return pd.read_csv(path, usecols=lambda c: c in set(columns))


def tile_overlap_px(result_dir: str, config: dict, width: int, height: int) -> tuple[int, int]:
    """Tile overlap in x, y from the nominal grid in tile_positions.csv (else the config %)."""
    path = os.path.join(result_dir, "5_2d_global", "tile_positions", "tile_positions.csv")
    table = _read(path, ["nom_x", "nom_y"])
    out = []
    for column, size in (("nom_x", width), ("nom_y", height)):
        steps = np.diff(np.unique(np.round(table[column]))) if table is not None else []
        steps = [s for s in steps if s > 0]
        if steps:
            out.append(int(round(size - min(steps))))
        else:
            pct = config.get("pre_align_params", {}).get("tile_overlap_pct", 15)
            out.append(int(round(size * pct / 100)))
    return out[0], out[1]


def raw_detections(result_dir: str, tile: str, channel_ids: list[str]) -> pd.DataFrame:
    """Tile-local raw boxes (2_2d_filtered, else 1_2d_raw) of the given channel ids."""
    columns = ["detection_id", "x1", "y1", "x2", "y2", "source_image", "raw_z"]
    parts = []
    for ch in channel_ids:
        for stage in ("2_2d_filtered", "1_2d_raw"):
            table = _read(os.path.join(result_dir, stage, f"{tile}_{ch}_result.csv"), columns)
            if table is not None:
                if len(table):
                    table["channel_id"] = ch
                    parts.append(table)
                break
    if not parts:
        return pd.DataFrame(columns=columns + ["channel_id"])
    return pd.concat(parts, ignore_index=True).drop_duplicates("detection_id")


def fused_winners(result_dir: str, tile: str, ch: str) -> dict:
    table = _read(os.path.join(result_dir, "3_2d_aligned_fusion", f"{tile}_{ch}_result.csv"),
                  ["detection_id", "winner_detection_id"])
    if table is None:
        return {}
    table = table.dropna()
    return dict(zip(table["detection_id"], table["winner_detection_id"]))


def tile_tracks(result_dir: str, tile: str, ch: str, second_id: str | None,
                members: pd.DataFrame, classes: dict, stacks: StackIndex) -> pd.DataFrame:
    """One row per track with members in this tile: its box on the middle layer, raw tile frame."""
    sub = members[members["tile_name"] == tile]
    if sub.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    raw = raw_detections(result_dir, tile, [ch] + ([second_id] if second_id else []))
    winners = fused_winners(result_dir, tile, ch)
    raw_id = sub["detection_id"].map(lambda d: winners.get(d, d))
    raw = raw.set_index("detection_id")
    found = raw_id.isin(raw.index)
    if (~found).mean() > 0.01:
        raise ValueError(f"{ch} tile {tile}: {int((~found).sum())}/{len(sub)} track members "
                         "have no raw detection")
    sub = sub[found.values]
    boxes = raw.loc[raw_id[found].values]
    z = stacks.slice_index(tile, boxes["source_image"], boxes["raw_z"])
    rows = pd.DataFrame({"track_id": sub["track_id"].values, "z": z,
                         **{k: boxes[k].values.astype(float) for k in ("x1", "y1", "x2", "y2")}})
    out = []
    for track_id, group in rows.groupby("track_id", sort=False):
        z_min, z_max = int(group["z"].min()), int(group["z"].max())
        middle = int(np.floor((z_min + z_max) / 2 + 0.5))
        best = group.iloc[int(np.argmin(np.abs(group["z"].values - middle)))]
        out.append(dict(track_id=track_id, **{"class": base_class(classes[track_id])},
                        x1=best["x1"], y1=best["y1"], x2=best["x2"], y2=best["y2"],
                        z=int(best["z"]), z_min=z_min, z_max=z_max, n_members=len(group)))
    return pd.DataFrame(out, columns=TRACK_COLUMNS)


class BlockPlacer:
    """Global (Stage 3) box of a block given in one channel's raw tile coordinates.

    raw -> aligned: the channel's Stage 2.5 shift at the tile's median depth (dx, dy, dz;
    a depth profile moves xy by a few px at most, irrelevant for a region share);
    aligned -> global: the frame XML placement.
    """

    def __init__(self, config: dict, result_dir: str, channel: str, stacks: StackIndex):
        from src.utils.saved_view import stage3_geometry
        tile_size = int((config.get("detection_params") or {}).get("tILESIZE", 2048))
        self.geometry = stage3_geometry(config["paths"]["pATHXML"], tile_size)
        if not self.geometry:
            raise ValueError(f"cannot read tile placement from {config['paths']['pATHXML']}")
        self.result_dir, self.channel, self.stacks = result_dir, channel, stacks
        self._base, self._shift = {}, {}

    def z_base(self, tile: str) -> int:
        if tile not in self._base:
            table = raw_detections(self.result_dir, tile, [self.channel])
            base = 1   # pipeline convention: raw_z = stack index + 1
            if not table.empty:
                index = self.stacks.slice_index(tile, table["source_image"], table["raw_z"])
                base = int((table["raw_z"].to_numpy() - index)[0])
            self._base[tile] = base
        return self._base[tile]

    def shift(self, tile: str):
        if tile not in self._shift:
            import json
            path = os.path.join(self.result_dir, "3_2d_aligned", f"{tile}_offsets.json")
            with open(path, encoding="utf-8") as f:
                entry = json.load(f)[self.channel]
            self._shift[tile] = (float(entry.get("dx", 0)), float(entry.get("dy", 0)), int(entry.get("dz", 0)))
        return self._shift[tile]

    def global_box(self, tile, z0, y0, x0, size_xy, size_z):
        _, abs_x, abs_y, tile_z0 = self.geometry[tile]
        dx, dy, dz = self.shift(tile)
        gz0 = z0 + self.z_base(tile) + dz - tile_z0
        return (x0 + dx + abs_x, y0 + dy + abs_y, gz0, x0 + size_xy + dx + abs_x,
                y0 + size_xy + dy + abs_y, gz0 + size_z)


# ── Block grid and sampling ─────────────────────────────────────────────────

def block_grid(shape, overlap, params) -> dict:
    """Non-overlapping scoring blocks inside the tile core (the part no neighbour covers)."""
    nz, height, width = shape
    size, size_z, margin = params["block_xy"], params["block_z"], params["core_safety_px"]
    grid = {}
    for axis, extent, ov in (("x", width, overlap[0]), ("y", height, overlap[1])):
        lo, hi = ov + margin, extent - ov - margin
        count = max(0, (hi - lo) // size)
        start = lo + ((hi - lo) - count * size) // 2
        grid[axis] = [start + k * size for k in range(count)]
    grid["z"] = list(range(0, nz - size_z + 1, size_z))
    return grid


def count_in_blocks(cx, cy, cz, grid, params) -> dict:
    """Detections per block, keyed (z0, y0, x0)."""
    counts = defaultdict(int)
    if not (grid["x"] and grid["y"] and grid["z"]):
        return counts
    size, size_z = params["block_xy"], params["block_z"]
    bx = np.floor((np.asarray(cx) - grid["x"][0]) / size).astype(int)
    by = np.floor((np.asarray(cy) - grid["y"][0]) / size).astype(int)
    bz = np.floor((np.asarray(cz) - grid["z"][0]) / size_z).astype(int)
    keep = ((bx >= 0) & (bx < len(grid["x"])) & (by >= 0) & (by < len(grid["y"]))
            & (bz >= 0) & (bz < len(grid["z"])))
    for x, y, z in zip(bx[keep], by[keep], bz[keep]):
        counts[(grid["z"][z], grid["y"][y], grid["x"][x])] += 1
    return counts


def choose_blocks(candidates: list[dict], n_blocks: int, rng: np.random.Generator) -> tuple[list[dict], list]:
    """One block per depth bin (equal-width bins over the candidates' z range), random within the bin.

    Bins with no candidate give their pick to a random remaining candidate.
    """
    if n_blocks <= 0:
        return [], []
    if len(candidates) <= n_blocks:
        return list(candidates), []
    z = np.array([c["z0"] for c in candidates], dtype=float)
    edges = np.linspace(z.min(), z.max() + 1e-9, n_blocks + 1)
    bins = np.clip(np.digitize(z, edges[1:-1]), 0, n_blocks - 1)
    chosen = []
    for b in range(n_blocks):
        members = np.flatnonzero(bins == b)
        if members.size:
            chosen.append(int(rng.choice(members)))
    rest = [i for i in range(len(candidates)) if i not in chosen]
    while len(chosen) < n_blocks and rest:
        chosen.append(rest.pop(int(rng.integers(len(rest)))))
    strata = [dict(bin=b, z_from=float(edges[b]), z_to=float(edges[b + 1]),
                   n_candidates=int((bins == b).sum())) for b in range(n_blocks)]
    picked = []
    for i in chosen:
        block = dict(candidates[i])
        block["depth_bin"] = int(bins[i])
        picked.append(block)
    return sorted(picked, key=lambda c: c["z0"]), strata


# ── Export ──────────────────────────────────────────────────────────────────

def crop_stack(files: list[str], z0: int, z1: int, y0: int, y1: int, x0: int, x1: int,
               cache: dict) -> np.ndarray:
    planes = []
    for z in range(z0, z1):
        if files[z] not in cache:
            cache.clear()   # blocks are exported tile by tile, slice by slice
            cache[files[z]] = tifffile.imread(files[z])
        image = cache[files[z]]
        if image.ndim == 3:
            image = image[..., 0]
        planes.append(np.asarray(image[y0:y1, x0:x1], dtype=np.uint16))
    return np.stack(planes)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Sample config used for the pipeline run")
    parser.add_argument("--channels", nargs="+", help="Channels to sample (default: all active soma channels)")
    parser.add_argument("--n-blocks", type=int, default=5, help="Blocks per channel")
    parser.add_argument("--n-empty", type=int, default=1,
                        help="How many of them are drawn from tissue blocks with no track of the channel "
                             "(checks for cells missed where nothing was detected); the rest come from "
                             "blocks with tracks, one per depth bin")
    parser.add_argument("--block-xy", type=int, default=256, help="Scoring block size in x and y (px)")
    parser.add_argument("--block-z", type=int, default=12, help="Scoring block depth (layers)")
    parser.add_argument("--guard-xy", type=int, default=32, help="Context shown around the block (px)")
    parser.add_argument("--guard-z", type=int, default=4, help="Context layers above and below the block")
    parser.add_argument("--core-safety-px", type=int, default=48,
                        help="Extra margin inside the tile overlap (channel shifts, seam offsets)")
    parser.add_argument("--tissue-channel", default="auto",
                        help="Channel whose detections mark tissue ('auto' = first nuclear channel; 'none')")
    parser.add_argument("--tissue-min", type=int, default=20,
                        help="Minimum tissue-channel detections in a block for it to be sampled")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--registration", help="Registration_ants run directory (needed for --regions)")
    parser.add_argument("--regions", nargs="+", default=[],
                        help="Only blocks inside these structures (CCF ids or acronyms, subtrees included)")
    parser.add_argument("--exclude-regions", nargs="+", default=[], help="Structures removed from --regions")
    parser.add_argument("--min-region-frac", type=float, default=0.8,
                        help="Share of a block's volume that must lie in the region")
    parser.add_argument("--ontology", default=DEFAULT_ONTOLOGY, help="CCF ontology JSON (for --regions)")
    parser.add_argument("--sample-name", help="Name stored in the session (default: result folder's parent)")
    parser.add_argument("--out", help="Session folder (default: <pATHRESULT>/gt3d/session_<date>)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = localize_config_paths(load_config(args.config))
    require_resolved_result_dir(config)
    result_dir = config["paths"]["pATHRESULT"]
    routing = {r["id"]: r for r in config["channels_routing"] if r.get("active", True)}
    channels = args.channels or [c for c, r in routing.items() if r["type"] == "soma"]
    tissue = args.tissue_channel
    if tissue == "auto":
        tissue = next((c for c, r in routing.items() if r["type"] == "tf"), "none")
    spec = RegionSpec(Ontology(args.ontology) if args.regions else None, args.regions, args.exclude_regions)
    registration = None
    if not spec.whole:
        if not args.registration:
            raise SystemExit("--regions needs --registration")
        registration = RegistrationRun(args.registration, config)
    params = dict(n_blocks=args.n_blocks, block_xy=args.block_xy, block_z=args.block_z,
                  guard_xy=args.guard_xy, guard_z=args.guard_z, core_safety_px=args.core_safety_px,
                  tissue_channel=tissue, tissue_min=args.tissue_min, seed=args.seed,
                  region=spec.describe(), min_region_frac=args.min_region_frac if not spec.whole else None,
                  registration=registration.describe() if registration else None)
    sample = args.sample_name or os.path.basename(os.path.dirname(os.path.normpath(result_dir)))
    out = args.out or os.path.join(result_dir, "gt3d", "session_" + now_iso()[:10].replace("-", ""))
    if os.path.exists(os.path.join(out, "session.json")):
        raise SystemExit(f"{out} already holds a session; pass another --out (annotations are never overwritten)")

    stacks = {ch: StackIndex(config["paths"][routing[ch]["dir_key"]]) for ch in channels}
    tiles = sorted(set.intersection(*(set(s.dirs) for s in stacks.values())))
    print(f"[gt3d] sample {sample}: {len(tiles)} tiles, channels {channels}, tissue channel {tissue}")

    first = stacks[channels[0]]
    nz, height, width = _tile_shape(first, tiles[0])
    overlap = tile_overlap_px(result_dir, config, width, height)
    grid = block_grid((nz, height, width), overlap, params)
    print(f"[gt3d] tile {width}x{height}x{nz}, overlap {overlap} px, "
          f"{len(grid['x'])}x{len(grid['y'])}x{len(grid['z'])} candidate blocks per tile")

    tissue_counts = {}
    if tissue != "none":
        tissue_stack = StackIndex(config["paths"][routing[tissue]["dir_key"]])
        for tile in tiles:
            table = raw_detections(result_dir, tile, [tissue])
            if table.empty or tile not in tissue_stack.dirs:
                tissue_counts[tile] = {}
                continue
            z = tissue_stack.slice_index(tile, table["source_image"], table["raw_z"])
            tissue_counts[tile] = count_in_blocks((table["x1"] + table["x2"]) / 2,
                                                  (table["y1"] + table["y2"]) / 2, z, grid, params)

    session = dict(sample=sample, config=os.path.abspath(args.config), result_dir=result_dir,
                   created=now_iso(), git_commit=git_commit(), params=params,
                   tile_shape=[nz, height, width], overlap_px=list(overlap),
                   channels={}, blocks=[])
    os.makedirs(os.path.join(out, "blocks"), exist_ok=True)

    for ch_index, ch in enumerate(channels):
        rng = np.random.default_rng([args.seed, ch_index])
        members = pd.read_csv(os.path.join(result_dir, "6_3d_global", f"{ch}_track_members.csv"),
                              usecols=["track_id", "detection_id", "tile_name"])
        tracked = pd.read_csv(os.path.join(result_dir, "6_3d_global", f"{ch}_3d_tracked.csv"),
                              usecols=["track_id", "class"])
        classes = dict(zip(tracked["track_id"], tracked["class"]))
        members = members[members["track_id"].isin(classes)]
        second_id = routing[ch].get("second_intensity_id") if routing[ch].get("double_exposure") else None
        second_stack = (StackIndex(config["paths"][routing[ch]["second_intensity_dir_key"]])
                        if second_id else None)
        tracks_by_tile = {tile: tile_tracks(result_dir, tile, ch, second_id, members, classes, stacks[ch])
                          for tile in tiles}

        placer = BlockPlacer(config, result_dir, ch, stacks[ch]) if registration else None
        n_outside = 0
        with_cells, empty = [], []
        for tile in tiles:
            tracks = tracks_by_tile[tile]
            track_counts = count_in_blocks((tracks["x1"] + tracks["x2"]) / 2,
                                           (tracks["y1"] + tracks["y2"]) / 2, tracks["z"], grid, params)
            for z0 in grid["z"]:
                for y0 in grid["y"]:
                    for x0 in grid["x"]:
                        n_tissue = tissue_counts.get(tile, {}).get((z0, y0, x0), 0)
                        if tissue != "none" and n_tissue < args.tissue_min:
                            continue
                        n_tracks = track_counts.get((z0, y0, x0), 0)
                        block = dict(tile=tile, z0=z0, y0=y0, x0=x0, tissue_count=n_tissue, n_tracks=n_tracks)
                        if placer is not None:
                            share = region_fraction(registration, spec, placer.global_box(
                                tile, z0, y0, x0, args.block_xy, args.block_z))
                            if share < args.min_region_frac:
                                n_outside += 1
                                continue
                            block["region_fraction"] = round(share, 3)
                        (with_cells if n_tracks else empty).append(block)
        n_empty = min(args.n_empty, args.n_blocks, len(empty))
        picked, strata = choose_blocks(with_cells, args.n_blocks - n_empty, rng)
        for block in picked:
            block["stratum"] = "cells"
        for i in sorted(rng.choice(len(empty), size=n_empty, replace=False).tolist()) if n_empty else []:
            picked.append(dict(empty[i], stratum="empty", depth_bin=None))
        if placer is not None:
            print(f"[gt3d] {ch}: {n_outside} tissue blocks dropped, < {args.min_region_frac:.0%} in {spec.label}")
        print(f"[gt3d] {ch}: {len(with_cells)} tissue blocks with tracks, {len(empty)} without; "
              f"sampled {len(picked) - n_empty} + {n_empty}")
        session["channels"][ch] = dict(
            strata={"cells": dict(n_candidates=len(with_cells), n_sampled=len(picked) - n_empty),
                    "empty": dict(n_candidates=len(empty), n_sampled=n_empty)},
            depth_bins=strata)

        cache, cache2 = {}, {}
        for k, block in enumerate(picked):
            tile = block["tile"]
            files = stacks[ch].files(tile)
            g, gz = args.guard_xy, args.guard_z
            cz0, cz1 = max(0, block["z0"] - gz), min(len(files), block["z0"] + args.block_z + gz)
            cy0, cy1 = max(0, block["y0"] - g), min(height, block["y0"] + args.block_xy + g)
            cx0, cx1 = max(0, block["x0"] - g), min(width, block["x0"] + args.block_xy + g)
            block_id = f"{ch}_{k + 1:02d}_{tile}_z{block['z0']}"
            folder = os.path.join(out, "blocks", block_id)
            os.makedirs(folder, exist_ok=True)
            tifffile.imwrite(os.path.join(folder, "image.tif"),
                             crop_stack(files, cz0, cz1, cy0, cy1, cx0, cx1, cache))
            if second_stack is not None:
                files2 = second_stack.files(tile)
                if [os.path.basename(f) for f in files2] != [os.path.basename(f) for f in files]:
                    raise ValueError(f"{tile}: {ch} and {second_id} slice lists differ")
                tifffile.imwrite(os.path.join(folder, "image2.tif"),
                                 crop_stack(files2, cz0, cz1, cy0, cy1, cx0, cx1, cache2))

            tracks = tracks_by_tile[tile]
            cx = (tracks["x1"] + tracks["x2"]) / 2
            cy = (tracks["y1"] + tracks["y2"]) / 2
            sel = tracks[(cx >= cx0) & (cx < cx1) & (cy >= cy0) & (cy < cy1)
                         & (tracks["z"] >= cz0) & (tracks["z"] < cz1)].copy()
            for key in ("x1", "x2"):
                sel[key] -= cx0
            for key in ("y1", "y2"):
                sel[key] -= cy0
            for key in ("z", "z_min", "z_max"):
                sel[key] -= cz0
            write_rows(os.path.join(folder, "pred_tracks.csv"), TRACK_COLUMNS, sel.to_dict("records"))

            inner = dict(x0=block["x0"] - cx0, x1=block["x0"] + args.block_xy - cx0,
                         y0=block["y0"] - cy0, y1=block["y0"] + args.block_xy - cy0,
                         z0=block["z0"] - cz0, z1=block["z0"] + args.block_z - cz0)
            sx = (sel["x1"] + sel["x2"]) / 2
            sy = (sel["y1"] + sel["y2"]) / 2
            n_inner = int(((sx >= inner["x0"]) & (sx < inner["x1"]) & (sy >= inner["y0"])
                           & (sy < inner["y1"]) & (sel["z"] >= inner["z0"]) & (sel["z"] < inner["z1"])).sum())
            meta = dict(block_id=block_id, sample=sample, channel=ch, tile=tile,
                        origin=dict(x=cx0, y=cy0, z=cz0), shape=[cz1 - cz0, cy1 - cy0, cx1 - cx0],
                        inner=inner, stratum=block["stratum"], depth_bin=block.get("depth_bin"),
                        region_fraction=block.get("region_fraction"),
                        tissue_count=block["tissue_count"],
                        n_tracks_in_scoring_box=n_inner, image_dir=os.path.dirname(files[0]),
                        slice_files=[os.path.basename(f) for f in files[cz0:cz1]],
                        second_exposure=second_id)
            write_json(os.path.join(folder, "block.json"), meta)
            session["blocks"].append(dict(block_id=block_id, channel=ch, stratum=block["stratum"],
                                          depth_bin=block.get("depth_bin")))
            print(f"[gt3d]   {block_id}: {n_inner} tracks in scoring box, {len(sel)} shown")
        write_json(os.path.join(out, "session.json"), session)
    print(f"[gt3d] session written to {out}")


if __name__ == "__main__":
    main()

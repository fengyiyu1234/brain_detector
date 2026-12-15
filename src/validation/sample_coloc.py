"""Step 1 of the colocalization review: draw Stage 4 cells and export their crops.

    python -m src.validation.sample_coloc --validation-config config/validation/tsc_coloc.json
    python -m src.validation.sample_coloc --validation-config ... --samples TSC_FF8 TSC_FW6 --out <pilot dir>

The validation config (JSON, // comments allowed; see
config_example/validation_coloc.example.json) names the samples (detector config,
registration run, group), the region, the allocation per stratum and the display.

Per sample, cells are stratified by predicted TF-marker combination x YOLO soma form
(x MADM colour with strata_by_color), drawn by systematic sampling along
(tile, depth, y, x) within each stratum (equal probability, spread over tiles and
depths), and the stratum sizes are stored for weighting. Every sample gets the same
allocation. The items of all samples are shuffled together and named at random, so the
review shows neither the sample nor the group.

Crops: every display channel's raw tile, moved into the stitching frame with its own
Stage 2.5 shift (xy profile over depth + integer dz), so channels line up as the
pipeline saw them. The cell is shown in the tile its centroid came from; boxes of
nuclei found in a neighbouring tile can be off by the seam offset (1-2 px).
Display contrast is fixed per sample and channel (not per cell), so a dim channel is
not stretched into an apparent signal.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config.loader import _strip_comments, load_config, require_resolved_result_dir
from src.core.nucleus_align import evaluate
from src.utils.saved_view import stage3_geometry
from src.validation.atlas import (Ontology, RegionSpec, RegistrationRun, localize_config_paths,
                                  to_local)
from src.validation.coloc_common import (all_strata, allocation_for, now_iso, parse_cell_class,
                                         stratum_key, systematic_sample, write_json)
from src.validation.sample_blocks import StackIndex

DEFAULTS = {
    "allocation": {"default": 10, "neuron|Sox9-Olig2-": 30},
    "strata_by_color": False,
    "label_color": False,
    "repeat_fraction": 0.05,
    "crop_xy_px": 160,
    "crop_margin_px": 24,
    "context_z": 3,
    "min_image_bytes": 1_000_000,
    "contrast_percentiles": [1, 99.5],
    "seed": 20261214,
    "read_threads": 16,
}
COLOURS = {"RFP": "red", "GFP": "green", "GFP2": "green", "Sox9": "cyan", "Olig2": "magenta"}


def load_validation_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.loads(_strip_comments(f.read()))
    out = dict(DEFAULTS)
    out.update(cfg)
    names = [s["name"] for s in out["samples"]]
    if len(set(names)) != len(names):
        raise ValueError("sample names must be unique")
    out["_path"] = os.path.abspath(path)
    return out


# ── Image reading ───────────────────────────────────────────────────────────

def read_rows(path: str, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """uint16 plane[y0:y1, x0:x1] (zero-padded outside), decoding only the strips needed."""
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint16)
    # An open handle: tifffile would otherwise resolve the real path, slow on network drives.
    with open(path, "rb") as handle, tifffile.TiffFile(handle) as tif:
        page = tif.pages[0]
        height, width = page.shape[:2]
        ya, yb, xa, xb = max(y0, 0), min(y1, height), max(x0, 0), min(x1, width)
        if ya >= yb or xa >= xb:
            return out
        try:
            rps = int(page.rowsperstrip)
            if page.is_tiled or len(page.shape) != 2 or rps <= 0:
                raise ValueError
            strips = []
            for i in range(ya // rps, (yb - 1) // rps + 1):
                tif.filehandle.seek(page.dataoffsets[i])
                segment, _, _ = page.decode(tif.filehandle.read(page.databytecounts[i]), i)
                strips.append(np.asarray(segment).reshape(-1, width))
            rows = np.concatenate(strips)[ya - (ya // rps) * rps:][:yb - ya]
        except Exception:   # tiled / unusual layout: decode the whole plane
            plane = page.asarray()
            rows = (plane[..., 0] if plane.ndim == 3 else plane)[ya:yb]
        out[ya - y0:yb - y0, xa - x0:xb - x0] = rows[:, xa:xb]
    return out


class ChannelTiles:
    """One channel's raw tile stacks and Stage 2.5 shifts into the stitching frame."""

    def __init__(self, ch: str, image_dir: str, result_dir: str, min_bytes: int):
        self.ch, self.result_dir, self.min_bytes = ch, result_dir, int(min_bytes)
        self.stacks = StackIndex(image_dir)
        self._base, self._shift = {}, {}

    def files(self, tile):
        return self.stacks.files(tile)

    def z_base(self, tile: str) -> int:
        """raw_z of the first file of the tile stack (raw_z = file index + base)."""
        if tile not in self._base:
            base = None
            for stage in ("2_2d_filtered", "1_2d_raw"):
                path = os.path.join(self.result_dir, stage, f"{tile}_{self.ch}_result.csv")
                if not os.path.isfile(path):
                    continue
                table = pd.read_csv(path, usecols=["source_image", "raw_z"], nrows=200)
                if table.empty:
                    continue
                position = {os.path.basename(p): i for i, p in enumerate(self.files(tile))}
                names = table["source_image"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-1]
                index = names.map(position)
                known = index.notna()
                if known.any():
                    offsets = (table["raw_z"][known] - index[known]).astype(int).unique()
                    if len(offsets) != 1:
                        raise ValueError(f"{self.ch} {tile}: raw_z and file order disagree")
                    base = int(offsets[0])
                    break
            self._base[tile] = 1 if base is None else base   # pipeline convention: raw_z = index + 1
        return self._base[tile]

    def shift(self, tile: str):
        """(knots, dx, dy, dz) of this channel in the tile (aligned = raw + shift)."""
        if tile not in self._shift:
            path = os.path.join(self.result_dir, "3_2d_aligned", f"{tile}_offsets.json")
            with open(path, encoding="utf-8") as f:
                entry = json.load(f).get(self.ch)
            if entry is None:
                raise KeyError(f"{path} has no shift for {self.ch}")
            self._shift[tile] = (entry.get("z_profile") or [], float(entry.get("dx", 0)),
                                 float(entry.get("dy", 0)), int(entry.get("dz", 0)))
        return self._shift[tile]

    def crop_plan(self, tile: str, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> list:
        """Reads for an aligned-frame crop: aligned layers z0..z1-1 (raw_z convention),
        px [y0:y1, x0:x1]. One (path or None, ry, rx, height, width) per layer."""
        files = self.files(tile)
        base = self.z_base(tile)
        knots, dx, dy, dz = self.shift(tile)
        plan = []
        for za in range(z0, z1):
            raw_z = za - dz
            index = raw_z - base
            if not 0 <= index < len(files):
                plan.append((None, 0, 0, y1 - y0, x1 - x0))
                continue
            if knots:
                ex, ey = evaluate(knots, [raw_z])
                sx, sy = float(ex[0]), float(ey[0])
            else:
                sx, sy = dx, dy
            plan.append((files[index], int(round(y0 - sy)), int(round(x0 - sx)), y1 - y0, x1 - x0))
        return plan

    def read_plane(self, step) -> np.ndarray:
        path, ry, rx, height, width = step
        if path is None or os.path.getsize(path) < self.min_bytes:   # blank padding plane
            return np.zeros((height, width), dtype=np.uint16)
        return read_rows(path, ry, ry + height, rx, rx + width)


def read_crops(readers: dict, plans: dict, pool) -> dict:
    """{channel: (Z, Y, X) crop} with every plane read in the thread pool."""
    jobs = [(ch, k, step) for ch, plan in plans.items() for k, step in enumerate(plan)]
    planes = list(pool.map(lambda job: readers[job[0]].read_plane(job[2]), jobs))
    out = {ch: [None] * len(plan) for ch, plan in plans.items()}
    for (ch, k, _), plane in zip(jobs, planes):
        out[ch][k] = plane
    return {ch: np.stack(v) for ch, v in out.items()}


# ── Cells ───────────────────────────────────────────────────────────────────

def load_cells(result_dir: str, soma_channels, tf_channels) -> pd.DataFrame:
    """Every Stage 4 cell: coloc_id, centroid (global), tile, class parts."""
    folder = os.path.join(result_dir, "7_colocalization", "cell_centroids")
    frames = []
    for path in sorted(glob.glob(os.path.join(folder, "ob_*.csv"))):
        cls = os.path.basename(path)[3:-4]
        table = pd.read_csv(path, usecols=["coloc_id", "cx", "cy", "z", "tile_name"])
        if table.empty:
            continue
        parts = parse_cell_class(cls, soma_channels, tf_channels)
        table["class"] = cls
        table["form"] = parts["form"]
        table["color"] = parts["color"]
        for ch, v in parts["tf"].items():
            table[f"tf_{ch}"] = v
        frames.append(table)
    if not frames:
        raise FileNotFoundError(f"no cell centroid tables in {folder}")
    cells = pd.concat(frames, ignore_index=True)
    if cells["coloc_id"].duplicated().any():
        raise ValueError(f"{folder}: a cell appears in two classes")
    return cells


def source_boxes(result_dir: str, coloc_ids) -> pd.DataFrame:
    """Global 3D boxes of the soma and TF tracks behind the given cells."""
    wanted = set(coloc_ids)
    columns = ["coloc_id", "channel", "track_id", "x1_3d", "y1_3d", "x2_3d", "y2_3d", "z_min", "z_max"]
    parts = [chunk[chunk["coloc_id"].isin(wanted)] for chunk in pd.read_csv(
        os.path.join(result_dir, "7_colocalization", "coloc_source_3d.csv"), usecols=columns,
        chunksize=500_000)]
    return pd.concat(parts, ignore_index=True)


def display_tile(geometry: dict, tile_size: int, gx: float, gy: float, fallback: str) -> str:
    """Tile whose image holds the point farthest from its edges (cells in a tile overlap
    are shown in the tile where they are most central)."""
    best, best_margin = None, -np.inf
    for tile, (_, abs_x, abs_y, _) in geometry.items():
        lx, ly = gx - abs_x, gy - abs_y
        margin = min(lx, ly, tile_size - lx, tile_size - ly)
        if margin > best_margin:
            best, best_margin = tile, margin
    if best is None or best_margin <= 0:
        if fallback not in geometry:
            raise KeyError(f"tile {fallback} is not in the frame XML")
        return fallback
    return best


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ── One sample ──────────────────────────────────────────────────────────────

def sample_one(entry: dict, vcfg: dict, spec: RegionSpec, rng: np.random.Generator, out: str,
               log=print) -> tuple[dict, list[dict]]:
    config = localize_config_paths(load_config(to_local(entry["config"])))
    require_resolved_result_dir(config)
    result_dir = config["paths"]["pATHRESULT"]
    routing = [r for r in config["channels_routing"] if r.get("active", True)]
    soma = [r["id"] for r in routing if r["type"] == "soma"]
    tf = [r["id"] for r in routing if r["type"] == "tf"]
    if not tf:
        raise ValueError(f"{entry['name']}: no TF channel to review")

    cells = load_cells(result_dir, soma, tf)
    n_all = len(cells)
    registration = None
    if entry.get("registration"):
        registration = RegistrationRun(entry["registration"], config)
    if not spec.whole:
        if registration is None:
            raise ValueError(f"{entry['name']}: a region is selected but no registration run is given")
        regions = registration.cell_regions()
        cells = cells.merge(regions, on="coloc_id", how="left")
        if cells["region_id"].isna().any():
            raise ValueError(f"{entry['name']}: {int(cells['region_id'].isna().sum())} cells are not registered")
        cells = cells[spec.contains(cells["region_id"].astype(np.int64))].reset_index(drop=True)
    log(f"[coloc] {entry['name']}: {len(cells)} of {n_all} cells in {spec.label}")

    by_color = bool(vcfg["strata_by_color"])
    tf_table = cells[[f"tf_{c}" for c in tf]].to_numpy(int)
    cells["stratum"] = [stratum_key(f, dict(zip(tf, bits)), col if by_color else None)
                        for f, col, bits in zip(cells["form"], cells["color"], tf_table.tolist())]
    colors = sorted(cells["color"].unique()) if by_color else None
    populations, sampled, picks = {}, {}, []
    for key in all_strata(tf, colors):
        members = cells[cells["stratum"] == key].sort_values(["tile_name", "z", "cy", "cx"])
        n = allocation_for(key, vcfg["allocation"])
        chosen = members.iloc[systematic_sample(len(members), n, rng)]
        populations[key], sampled[key] = int(len(members)), int(len(chosen))
        picks.append(chosen)
        log(f"[coloc]   {key}: {len(members)} cells, sampled {len(chosen)}")
    picked = pd.concat(picks, ignore_index=True)

    boxes = source_boxes(result_dir, picked["coloc_id"])
    tile_size = int((config.get("detection_params") or {}).get("tILESIZE", 2048))
    geometry = stage3_geometry(config["paths"]["pATHXML"], tile_size)
    if not geometry:
        raise ValueError(f"{entry['name']}: cannot read tile placement from {config['paths']['pATHXML']}")

    display = []
    for r in routing:
        display.append((r["id"], r["dir_key"]))
        if r.get("double_exposure"):
            display.append((r["second_intensity_id"], r["second_intensity_dir_key"]))
    readers = {ch: ChannelTiles(ch, config["paths"][key], result_dir, vcfg["min_image_bytes"])
               for ch, key in display}

    items, crops_by_item, pixels = [], {}, defaultdict(list)
    pool = ThreadPoolExecutor(max_workers=int(vcfg["read_threads"]))
    for n_done, (_, cell) in enumerate(picked.iterrows()):
        if n_done and n_done % 20 == 0:
            log(f"[coloc]   exported {n_done}/{len(picked)} cells")
        mine = boxes[boxes["coloc_id"] == cell["coloc_id"]]
        soma_rows = mine[mine["channel"].isin(soma)]
        if soma_rows.empty:
            raise ValueError(f"{entry['name']}: cell {cell['coloc_id']} has no soma source box")
        gx1, gy1 = soma_rows["x1_3d"].min(), soma_rows["y1_3d"].min()
        gx2, gy2 = soma_rows["x2_3d"].max(), soma_rows["y2_3d"].max()
        zmin, zmax = int(soma_rows["z_min"].min()), int(soma_rows["z_max"].max())
        tile = display_tile(geometry, tile_size, (gx1 + gx2) / 2, (gy1 + gy2) / 2, cell["tile_name"])
        _, abs_x, abs_y, z0 = geometry[tile]
        size = int(max(vcfg["crop_xy_px"], np.ceil(max(gx2 - gx1, gy2 - gy1)) + 2 * vcfg["crop_margin_px"]))
        cx, cy = (gx1 + gx2) / 2 - abs_x, (gy1 + gy2) / 2 - abs_y
        X0, Y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
        Z0 = zmin + z0 - int(vcfg["context_z"])
        Z1 = zmax + z0 + int(vcfg["context_z"]) + 1

        def local(row):
            return dict(channel=row["channel"], track_id=row["track_id"],
                        x1=float(row["x1_3d"] - abs_x - X0), y1=float(row["y1_3d"] - abs_y - Y0),
                        x2=float(row["x2_3d"] - abs_x - X0), y2=float(row["y2_3d"] - abs_y - Y0),
                        z_min=int(row["z_min"] + z0 - Z0), z_max=int(row["z_max"] + z0 - Z0))

        folder_id = f"x{rng.integers(16 ** 8):08x}"
        while any(it["folder_id"] == folder_id for it in items):
            folder_id = f"x{rng.integers(16 ** 8):08x}"
        folder = os.path.join(out, "items", folder_id)
        os.makedirs(folder, exist_ok=True)
        crops = {}
        images = read_crops(readers, {ch: readers[ch].crop_plan(tile, Z0, Z1, Y0, Y0 + size, X0, X0 + size)
                                      for ch, _ in display}, pool)
        for ch, _ in display:
            crop = images[ch]
            tifffile.imwrite(os.path.join(folder, f"image_{ch}.tif"), crop, compression="zlib")
            nonzero = crop[crop > 0]
            if nonzero.size:
                pixels[ch].append(rng.choice(nonzero, size=min(4000, nonzero.size), replace=False))
            crops[ch] = crop.shape
        crops_by_item[folder_id] = crops
        meta = dict(shape=[Z1 - Z0, size, size], soma_boxes=[local(r) for _, r in soma_rows.iterrows()],
                    soma_z=[zmin + z0 - Z0, zmax + z0 - Z0],
                    xy_um=(config.get("detection_params") or {}).get("xy_resolution_um"),
                    z_um=(config.get("detection_params") or {}).get("z_resolution_um"))
        write_json(os.path.join(folder, "meta.json"), meta)
        tf_rows = mine[mine["channel"].isin(tf)]
        write_json(os.path.join(folder, "pipeline.json"),
                   dict(cell_class=cell["class"], tf_boxes=[local(r) for _, r in tf_rows.iterrows()]))
        items.append(dict(folder_id=folder_id, sample=entry["name"], group=entry.get("group"),
                          stratum=cell["stratum"], coloc_id=cell["coloc_id"], cell_class=cell["class"],
                          form=cell["form"], color=cell["color"],
                          tf={c: int(cell[f"tf_{c}"]) for c in tf}, tile=tile,
                          global_center=[float((gx1 + gx2) / 2), float((gy1 + gy2) / 2), (zmin + zmax) / 2],
                          region_id=int(cell["region_id"]) if "region_id" in cell else None))

    pool.shutdown()
    lo_pct, hi_pct = vcfg["contrast_percentiles"]
    contrast = {}
    for ch, _ in display:
        values = np.concatenate(pixels[ch]) if pixels[ch] else np.array([0, 1])
        lo, hi = np.percentile(values, [lo_pct, hi_pct])
        contrast[ch] = [float(lo), float(max(hi, lo + 1))]
    for it in items:
        path = os.path.join(out, "items", it["folder_id"], "meta.json")
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        meta["contrast"] = contrast
        write_json(path, meta)

    info = dict(name=entry["name"], group=entry.get("group"), config=os.path.abspath(to_local(entry["config"])),
                result_dir=result_dir, registration=registration.describe() if registration else None,
                n_cells_sample=n_all, n_cells_region=int(len(cells)),
                soma_channels=soma, tf_channels=tf, populations=populations, sampled=sampled,
                display_channels=[ch for ch, _ in display],
                second_exposure_channels=[r["second_intensity_id"] for r in routing if r.get("double_exposure")])
    return info, items


# ── Main ────────────────────────────────────────────────────────────────────

def order_items(items: list[dict], repeat_fraction: float, rng: np.random.Generator):
    """Shuffle all samples' cells together, add repeats in the later half of the order,
    and number them c0001, c0002, ... -> (session items, key items).

    A repeat shows the same folder again; key item 'repeat_of' names the item id that
    showed it first (None for originals).
    """
    pool = [items[i] for i in rng.permutation(len(items))]
    n_repeat = int(round(repeat_fraction * len(pool)))
    sources = [pool[i] for i in rng.choice(len(pool), size=min(n_repeat, len(pool)), replace=False)]
    for source in sources:
        i = next(k for k, it in enumerate(pool) if it is source)
        position = int(rng.integers(max(i + 1, len(pool) // 2), len(pool) + 1))
        pool.insert(position, source)
    session_items, key_items, first = [], {}, {}
    for k, it in enumerate(pool, start=1):
        item_id = f"c{k:04d}"
        session_items.append(dict(item_id=item_id, folder=f"items/{it['folder_id']}"))
        key_items[item_id] = dict(it, repeat_of=first.get(it["folder_id"]))
        first.setdefault(it["folder_id"], item_id)
    return session_items, key_items


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-config", required=True)
    parser.add_argument("--samples", nargs="+", help="Only these sample names (e.g. a pilot)")
    parser.add_argument("--out", help="Session folder (default: output_dir of the validation config)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    vcfg = load_validation_config(args.validation_config)
    out = to_local(args.out or vcfg["output_dir"])
    if os.path.exists(os.path.join(out, "session.json")):
        raise SystemExit(f"{out} already holds a session; choose another --out (answers are never overwritten)")
    entries = [s for s in vcfg["samples"] if not args.samples or s["name"] in args.samples]
    missing = set(args.samples or ()) - {s["name"] for s in entries}
    if missing:
        raise SystemExit(f"unknown samples: {sorted(missing)}")
    region = vcfg.get("regions") or {}
    ontology = Ontology(vcfg["ontology_json"]) if region.get("include") else None
    spec = RegionSpec(ontology, region.get("include"), region.get("exclude"))
    os.makedirs(os.path.join(out, "items"), exist_ok=True)

    rng = np.random.default_rng(vcfg["seed"])
    samples, items = {}, []
    tf_sets = set()
    for entry in entries:
        info, sample_items = sample_one(entry, vcfg, spec, rng, out)
        samples[entry["name"]] = info
        items.extend(sample_items)
        tf_sets.add(tuple(info["tf_channels"]))
    if len(tf_sets) != 1:
        raise ValueError(f"samples have different TF panels {sorted(tf_sets)}; review them in separate sessions")

    session_items, key_items = order_items(items, vcfg["repeat_fraction"], rng)
    n_repeat = sum(1 for it in key_items.values() if it["repeat_of"])

    tf = list(next(iter(tf_sets)))
    soma = next(iter(samples.values()))["soma_channels"]
    display = next(iter(samples.values()))["display_channels"]
    second = set(next(iter(samples.values()))["second_exposure_channels"])
    session = dict(created=now_iso(), git_commit=git_commit(), validation_config=vcfg["_path"],
                   region=spec.describe(), tf_channels=tf, soma_channels=soma,
                   options=dict(label_color=bool(vcfg["label_color"]), strata_by_color=bool(vcfg["strata_by_color"])),
                   channels=[dict(id=ch, color=COLOURS.get(ch, "gray"), visible=ch not in second)
                             for ch in display],
                   items=session_items)
    key = dict(created=session["created"], allocation=vcfg["allocation"], seed=vcfg["seed"],
               region=spec.describe(), samples=samples, items=key_items)
    write_json(os.path.join(out, "key.json"), key)
    write_json(os.path.join(out, "session.json"), session)
    print(f"[coloc] {len(session_items)} items ({n_repeat} repeats) from {len(samples)} samples written to {out}")


if __name__ == "__main__":
    main()

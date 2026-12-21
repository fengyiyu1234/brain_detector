"""Hard-example mining, step 1: find likely YOLO soma errors in existing pipeline outputs.

Reads only CSVs the pipeline already wrote (no model, no images) plus the frame XML:

  6_3d_global/<ch>_3d_tracked.csv, <ch>_track_members.csv, <ch>_link_dedup.csv,
              <ch>_track_rejections.csv
  3_2d_aligned_fusion/<tile>_<ch>_result.csv      double-exposure channels: winning exposure
  7_colocalization/cell_centroids/ob_*.csv, coloc_source_3d.csv, coloc_decisions.csv

Every soma track (one cell in one MADM channel) gets features and flags:

  class errors
    glia_minority    final glia, only 1-2 layers voted glia and neuron layers outnumber them
                     (glia because of the "any glia layer -> glia" rule)
    mixed_class      any other track with both neuron and glia layers
    tile_conflict    on one layer two overlapping tiles gave the cell different classes
                     (link_dedup: the dropped box's class differs from the kept box's own)
    dn_glia          Stage 4: glia form, every TF negative
    neuron_tf_pos    Stage 4: neuron form, some TF positive
    glia_ate_neuron  Stage 4: this glia track suppressed a neuron track inside it
    low_score        best layer score below the channel's q-th percentile
  not a cell
    short            z extent <= 2 layers
    dim              representative layer mean below the q-th percentile
                     (per channel and, for double exposure, per winning exposure)
    tiny, huge       median box side below / above the q, 1-q percentiles
    tile_edge        representative box within --edge-px of its tile's image border
  box errors
    z_span_max       z extent reaches z_linker.soma.max_cell_z_span
    iomin_link       some layer linked only by IoMin (IoU below iou_thresh)

Layer votes count a box relabelled glia by cross-tile dedup as neuron (its own vote);
that disagreement is tile_conflict. Soma tracks are never rejected while
min_z_layers = 1, so <ch>_track_rejections.csv is only counted (summary).

Sampling, per sample (channels pooled, one candidate per Stage 4 cell): random control
tracks first (--random-frac of the total), then each flag in STRATA order up to --quota,
in random order, at most --per-tile-stratum per tile and stratum and --per-tile per tile
(random controls count towards --per-tile but are not capped).
A track picked for one stratum is not picked again; its other flags are listed.

Outputs in --out:
  candidates.csv          one row per candidate (stratum, all flags, boxes, tile, slice)
  summary.csv             per sample and channel: track count, count per flag, glia votes
  tracks/<sample>_<ch>.csv.gz   every track with its features (to resample without rereading)
  run.json                arguments, thresholds per sample and channel, git commit

  python -m src.training.mine_candidates --config config/TSC2/config_TSC_FF11.json \
      --out X:/Fengyi/TSC/hardmine/01
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

from src.config.loader import load_config, require_resolved_result_dir
from src.core.z_linker import stage3_link_params
from src.utils.saved_view import stage3_geometry
from src.validation.atlas import localize_config_paths, to_local
from src.validation.coloc_common import parse_cell_class

STRATA = (
    "glia_minority", "tile_conflict", "mixed_class", "dn_glia", "neuron_tf_pos",
    "glia_ate_neuron", "low_score", "z_span_max", "iomin_link", "tile_edge", "dim",
    "tiny", "huge", "short",
)
RANDOM = "random"

MEMBER_COLS = ["track_id", "detection_id", "tile_name", "slice_name", "z",
               "x1", "y1", "x2", "y2", "score", "mean", "class"]
TRACK_COLS = ["track_id", "class", "best_detection_id", "best_box_z", "z_min", "z_max",
              "member_count"]
DEDUP_COLS = ["detection_id", "class", "kept_detection_id", "kept_relabelled_glia"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def base_of(cls: pd.Series) -> pd.Series:
    return cls.astype(str).str.split("_", n=1).str[0]


def as_bool(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin(("true", "1"))


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ── Sample ──────────────────────────────────────────────────────────────────

def sample_name(config_path: str) -> str:
    name = os.path.splitext(os.path.basename(config_path))[0]
    return name[len("config_"):] if name.startswith("config_") else name


def load_sample(config_path: str) -> dict:
    config = localize_config_paths(require_resolved_result_dir(load_config(config_path)))
    routing = [r for r in config["channels_routing"] if r.get("active", True)]
    paths = config["paths"]
    xml = paths.get("pATHXML")
    runtime = os.path.join(to_local(paths["pATHRESULT"]), "runtime_config.json")
    if not xml and os.path.isfile(runtime):  # Stage 2.9 solved the positions in that run
        with open(runtime, encoding="utf-8") as fh:
            xml = (json.load(fh).get("paths") or {}).get("pATHXML")
    tile_size = int(config.get("detection_params", {}).get("tILESIZE", 2048))
    geometry = stage3_geometry(to_local(xml), tile_size) if xml else None
    return dict(
        name=sample_name(config_path), config_path=os.path.abspath(config_path),
        result_dir=to_local(paths["pATHRESULT"]), paths=paths,
        soma=[r for r in routing if r.get("type") == "soma"],
        tf=[r["id"] for r in routing if r.get("type") == "tf"],
        link=stage3_link_params(config.get("z_linker"))["soma"],
        geometry=geometry, tile_size=tile_size)


def stage4_tables(sample: dict, with_decisions: bool) -> dict:
    """Stage 4 lookups: (channel, track_id) -> coloc_id, coloc_id -> class, glia tracks
    that suppressed a neuron. Empty when Stage 4 has not run."""
    d7 = os.path.join(sample["result_dir"], "7_colocalization")
    out = {"track_cell": {}, "cell_class": {}, "ate_neuron": set()}
    src = os.path.join(d7, "coloc_source_3d.csv")
    if not os.path.isfile(src):
        log(f"  {sample['name']}: no Stage 4 output, Stage 4 flags off")
        return out
    soma_ids = {r["id"] for r in sample["soma"]}
    for chunk in pd.read_csv(src, usecols=["coloc_id", "channel", "track_id"], chunksize=1_000_000):
        chunk = chunk[chunk["channel"].isin(soma_ids)]
        out["track_cell"].update(zip(zip(chunk["channel"], chunk["track_id"]), chunk["coloc_id"]))
    for path in sorted(glob.glob(os.path.join(d7, "cell_centroids", "ob_*.csv"))):
        cls = os.path.basename(path)[3:-4]
        ids = pd.read_csv(path, usecols=["coloc_id"])["coloc_id"]
        out["cell_class"].update(dict.fromkeys(ids, cls))
    dec = os.path.join(d7, "coloc_decisions.csv")
    if with_decisions and os.path.isfile(dec):
        cols = ["stage", "channel", "other_track_id", "decision"]
        for chunk in pd.read_csv(dec, usecols=cols, dtype=str, chunksize=2_000_000):
            hit = chunk[(chunk["stage"] == "channel_cross_class_suppression")
                        & (chunk["decision"] == "rejected_neuron")]
            out["ate_neuron"].update(zip(hit["channel"], hit["other_track_id"]))
    return out


def winning_exposure(sample: dict, entry: dict, tiles) -> dict:
    """fused2d detection_id -> 'main' / 'second' (which exposure's box won the fusion)."""
    second_dir = sample["paths"].get(entry.get("second_intensity_dir_key") or "")
    if not entry.get("double_exposure") or not second_dir:
        return {}
    tail = "/" + "/".join(str(second_dir).replace("\\", "/").rstrip("/").split("/")[-2:]) + "/"
    folder = os.path.join(sample["result_dir"], "3_2d_aligned_fusion")
    out = {}
    for tile in sorted(set(tiles)):
        path = os.path.join(folder, f"{tile}_{entry['id']}_result.csv")
        if not os.path.isfile(path):
            continue
        t = pd.read_csv(path, usecols=["detection_id", "source_image"])
        second = t["source_image"].astype(str).str.replace("\\", "/", regex=False).str.contains(
            tail, regex=False)
        out.update(zip(t["detection_id"], np.where(second, "second", "main")))
    return out


# ── Features ────────────────────────────────────────────────────────────────

def consecutive_overlap(m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IoU / IoMin of each member with the previous member of its track (sorted by z)."""
    same = (m["track_id"].values[1:] == m["track_id"].values[:-1])
    b = m[["x1", "y1", "x2", "y2"]].to_numpy(float)
    p, c = b[:-1], b[1:]
    inter = (np.clip(np.minimum(p[:, 2], c[:, 2]) - np.maximum(p[:, 0], c[:, 0]), 0, None)
             * np.clip(np.minimum(p[:, 3], c[:, 3]) - np.maximum(p[:, 1], c[:, 1]), 0, None))
    ap = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    ac = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    iou = inter / (ap + ac - inter + 1e-8)
    iomin = inter / (np.minimum(ap, ac) + 1e-8)
    pad = lambda a, v: np.r_[v, a]
    return pad(same, False), pad(iou, np.nan), pad(iomin, np.nan)


def channel_tracks(sample: dict, entry: dict, s4: dict, q: dict, edge_px: float) -> tuple[pd.DataFrame, dict]:
    ch = entry["id"]
    d6 = os.path.join(sample["result_dir"], "6_3d_global")
    link = sample["link"]
    m = pd.read_csv(os.path.join(d6, f"{ch}_track_members.csv"), usecols=MEMBER_COLS)
    t = pd.read_csv(os.path.join(d6, f"{ch}_3d_tracked.csv"), usecols=TRACK_COLS)
    m["base"] = base_of(m["class"])

    # cross-tile dedup: a kept box relabelled glia voted neuron itself
    relabelled, conflict = set(), set()
    dpath = os.path.join(d6, f"{ch}_link_dedup.csv")
    n_dedup = 0
    if os.path.isfile(dpath):
        d = pd.read_csv(dpath, usecols=DEDUP_COLS)
        n_dedup = len(d)
        if n_dedup:
            rel = as_bool(d["kept_relabelled_glia"])
            relabelled = set(d.loc[rel, "kept_detection_id"])
            kept_base = d["kept_detection_id"].map(dict(zip(m["detection_id"], m["base"])))
            kept_own = np.where(rel, "neuron", kept_base)
            conflict = set(d.loc[base_of(d["class"]).values != kept_own, "kept_detection_id"])
    m["relabelled"] = m["detection_id"].isin(relabelled)
    m["conflict"] = m["detection_id"].isin(conflict)
    own = np.where(m["relabelled"], "neuron", m["base"])
    m["vote_glia"] = own == "glia"
    m["vote_neuron"] = own == "neuron"

    m = m.sort_values(["track_id", "z"], kind="stable").reset_index(drop=True)
    same, iou, iomin = consecutive_overlap(m)
    iomin_thr = link.get("link_iomin_thresh")
    m["iomin_link"] = (same & (iou < float(link["iou_thresh"]))
                       & (iomin >= (np.inf if iomin_thr is None else float(iomin_thr))))
    m["side"] = ((m["x2"] - m["x1"]) + (m["y2"] - m["y1"])) / 2
    expo = winning_exposure(sample, entry, m["tile_name"].unique())
    m["exposure"] = m["detection_id"].map(expo).fillna("main") if expo else "main"

    agg = m.groupby("track_id", sort=False).agg(
        n_glia_layers=("vote_glia", "sum"), n_neuron_layers=("vote_neuron", "sum"),
        n_relabelled=("relabelled", "sum"), n_conflict=("conflict", "sum"),
        n_iomin_links=("iomin_link", "sum"), score_max=("score", "max"),
        score_mean=("score", "mean"), side_med=("side", "median"),
        side_min=("side", "min"), side_max=("side", "max"), n_tiles=("tile_name", "nunique"))
    rep = m.set_index("detection_id")[["tile_name", "slice_name", "z", "x1", "y1", "x2", "y2",
                                       "score", "mean", "exposure"]]
    rep.columns = ["tile_name", "slice_name", "rep_z", "x1", "y1", "x2", "y2", "rep_score",
                   "rep_mean", "exposure"]
    tr = (t.merge(agg, left_on="track_id", right_index=True, how="left")
           .merge(rep, left_on="best_detection_id", right_index=True, how="left"))
    tr.insert(0, "channel", ch)
    tr.insert(0, "sample", sample["name"])
    tr["form"] = base_of(tr["class"])
    tr["z_extent"] = tr["z_max"] - tr["z_min"] + 1

    # tile frame (Stage 3 global = local + origin; global z = local z - z0)
    geo = sample["geometry"] or {}
    T = sample["tile_size"]
    org = tr["tile_name"].map(lambda n: geo.get(n, (None, np.nan, np.nan, np.nan)))
    ax = org.map(lambda g: g[1]).astype(float)
    ay = org.map(lambda g: g[2]).astype(float)
    tr["lx1"], tr["lx2"] = tr["x1"] - ax, tr["x2"] - ax
    tr["ly1"], tr["ly2"] = tr["y1"] - ay, tr["y2"] - ay
    tr["local_z"] = tr["rep_z"] + org.map(lambda g: g[3]).astype(float)
    tr["edge_px"] = np.minimum.reduce([tr["lx1"], tr["ly1"], T - tr["lx2"], T - tr["ly2"]])

    # Stage 4
    tr["coloc_id"] = [s4["track_cell"].get((ch, tid)) for tid in tr["track_id"]]
    tr["stage4_class"] = tr["coloc_id"].map(s4["cell_class"])
    soma_ids = [r["id"] for r in sample["soma"]]
    parsed = {c: parse_cell_class(c, soma_ids, sample["tf"]) for c in tr["stage4_class"].dropna().unique()}
    s4form = tr["stage4_class"].map(lambda c: parsed[c]["form"] if c in parsed else None)
    n_tf = tr["stage4_class"].map(lambda c: sum(parsed[c]["tf"].values()) if c in parsed else np.nan)
    has_tf = bool(sample["tf"])

    thr = {
        "low_score": float(tr["score_max"].quantile(q["score"])),
        "tiny": float(tr["side_med"].quantile(q["size"])),
        "huge": float(tr["side_med"].quantile(1 - q["size"])),
        "dim": {e: float(g.quantile(q["dim"])) for e, g in tr.groupby("exposure")["rep_mean"]},
        "max_cell_z_span": int(link["max_cell_z_span"]),
        "edge_px": edge_px,
    }
    glia = tr["form"] == "glia"
    f = {
        "glia_minority": glia & (tr["n_glia_layers"] <= 2) & (tr["n_neuron_layers"] > tr["n_glia_layers"]),
        "tile_conflict": tr["n_conflict"] > 0,
        "dn_glia": (s4form == "glia") & (n_tf == 0) if has_tf else pd.Series(False, index=tr.index),
        "neuron_tf_pos": (s4form == "neuron") & (n_tf > 0) if has_tf else pd.Series(False, index=tr.index),
        "glia_ate_neuron": pd.Series([(ch, tid) in s4["ate_neuron"] for tid in tr["track_id"]], index=tr.index),
        "low_score": tr["score_max"] < thr["low_score"],
        "z_span_max": tr["z_extent"] >= thr["max_cell_z_span"],
        "iomin_link": tr["n_iomin_links"] > 0,
        "tile_edge": tr["edge_px"] <= edge_px,
        "dim": tr["rep_mean"] < tr["exposure"].map(thr["dim"]),
        "tiny": tr["side_med"] < thr["tiny"],
        "huge": tr["side_med"] > thr["huge"],
        "short": tr["z_extent"] <= 2,
    }
    f["mixed_class"] = (tr["n_glia_layers"] > 0) & (tr["n_neuron_layers"] > 0) & ~f["glia_minority"]
    for name in STRATA:
        tr[f"f_{name}"] = f[name].fillna(False).astype(bool)

    rej = os.path.join(d6, f"{ch}_track_rejections.csv")
    n_rej = len(pd.read_csv(rej)) if os.path.isfile(rej) else 0
    multi = tr["member_count"] >= 2
    stats = {
        "sample": sample["name"], "channel": ch, "tracks": len(tr), "multi_layer": int(multi.sum()),
        "glia": int(glia.sum()), "neuron": int((~glia).sum()),
        "glia_with_neuron_layer": int((glia & (tr["n_neuron_layers"] > 0)).sum()),
        "glia_minority": int(f["glia_minority"].sum()),
        "glia_one_glia_layer": int((glia & (tr["n_glia_layers"] == 1) & (tr["n_neuron_layers"] > 0)).sum()),
        "glia_only_by_relabel": int((glia & (tr["n_glia_layers"] == 0)).sum()),
        "glia_flip_if_majority": int((glia & (2 * tr["n_glia_layers"] < tr["n_glia_layers"] + tr["n_neuron_layers"])).sum()),
        "link_dedup_rows": n_dedup, "track_rejections": n_rej,
        "stage4_cells_matched": int(tr["coloc_id"].notna().sum()),
    }
    stats["glia_minority_pct_of_glia"] = round(100 * stats["glia_minority"] / max(stats["glia"], 1), 2)
    stats["glia_flip_if_majority_pct"] = round(100 * stats["glia_flip_if_majority"] / max(stats["glia"], 1), 2)
    for name in STRATA:
        stats[f"n_{name}"] = int(tr[f"f_{name}"].sum())
    return tr, {"stats": stats, "thresholds": thr}


# ── Sampling ────────────────────────────────────────────────────────────────

def cell_key(row) -> str:
    return row.coloc_id if isinstance(row.coloc_id, str) else f"{row.channel}:{row.track_id}"


def sample_candidates(tracks: pd.DataFrame, quota: int, random_frac: float, per_tile,
                      per_tile_stratum: int, rng: np.random.Generator,
                      exclude_tiles=()) -> pd.DataFrame:
    """Candidates of one sample (all channels pooled); see the module docstring.
    per_tile None: twice an even share of all candidates over the sample's tiles."""
    pool = tracks[~tracks["tile_name"].isin(set(exclude_tiles))].reset_index(drop=True)
    flag_cols = [f"f_{s}" for s in STRATA]
    pops = {s: int(pool[f"f_{s}"].sum()) for s in STRATA}
    target = sum(min(p, quota) for p in pops.values())
    n_random = int(round(random_frac / (1 - random_frac) * target)) if random_frac < 1 else len(pool)
    if per_tile is None:
        n_tiles = max(pool["tile_name"].nunique(), 1)
        per_tile = max(per_tile_stratum, int(np.ceil(2 * (target + n_random) / n_tiles)))
    used, tile_total, rows = set(), Counter(), []

    def take(idx, stratum, cap_tile, cap_stratum, limit, population):
        per_tile_here = Counter()
        n = 0
        for i in idx:
            if n >= limit:
                break
            row = pool.iloc[i]
            key = cell_key(row)
            if key in used:
                continue
            if cap_tile and (tile_total[row.tile_name] >= per_tile
                             or per_tile_here[row.tile_name] >= per_tile_stratum):
                continue
            used.add(key)
            tile_total[row.tile_name] += 1
            per_tile_here[row.tile_name] += 1
            rows.append((i, stratum, population))
            n += 1

    take(rng.permutation(len(pool)), RANDOM, False, 0, n_random, len(pool))
    for s in STRATA:
        idx = np.flatnonzero(pool[f"f_{s}"].to_numpy())
        take(idx[rng.permutation(len(idx))], s, True, 0, quota, pops[s])
    if not rows:
        return pool.iloc[0:0].assign(stratum=[], stratum_population=[], flags=[])
    out = pool.iloc[[i for i, _, _ in rows]].copy()
    out["stratum"] = [s for _, s, _ in rows]
    out["stratum_population"] = [p for _, _, p in rows]
    names = np.array(STRATA)
    out["flags"] = [";".join(names[r]) for r in out[flag_cols].to_numpy(bool)]
    return out.reset_index(drop=True)


CANDIDATE_COLS = [
    "cand_id", "sample", "channel", "stratum", "flags", "stratum_population", "track_id",
    "coloc_id", "class", "stage4_class", "member_count", "z_min", "z_max", "z_extent",
    "n_glia_layers", "n_neuron_layers", "n_relabelled", "n_conflict", "n_iomin_links",
    "score_max", "score_mean", "rep_score", "rep_mean", "exposure", "side_med", "side_min",
    "side_max", "edge_px", "tile_name", "slice_name", "rep_z", "local_z", "x1", "y1", "x2", "y2",
    "lx1", "ly1", "lx2", "ly2", "best_detection_id", "result_dir", "config_path",
]


# ── Main ────────────────────────────────────────────────────────────────────

def parse_exclude(values) -> dict:
    """['TSC8=348900_355200,348900_366600'] -> {'TSC8': {...}}."""
    out = {}
    for v in values or ():
        name, _, tiles = v.partition("=")
        out.setdefault(name.strip(), set()).update(t.strip() for t in tiles.split(",") if t.strip())
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", nargs="+", required=True, help="sample detector configs")
    p.add_argument("--out", required=True)
    p.add_argument("--quota", type=int, default=20, help="candidates per stratum per sample")
    p.add_argument("--random-frac", type=float, default=0.15, help="share of random control tracks")
    p.add_argument("--per-tile", type=int, default=None,
                   help="max candidates per tile per sample (default: twice an even share)")
    p.add_argument("--per-tile-stratum", type=int, default=4, help="max per tile per stratum")
    p.add_argument("--score-q", type=float, default=0.05)
    p.add_argument("--dim-q", type=float, default=0.05)
    p.add_argument("--size-q", type=float, default=0.02)
    p.add_argument("--edge-px", type=float, default=4.0)
    p.add_argument("--exclude-tiles", action="append", default=[],
                   help="SAMPLE=tile1,tile2: tiles already in the training set (not sampled)")
    p.add_argument("--no-decisions", action="store_true",
                   help="skip coloc_decisions.csv (large); glia_ate_neuron stays empty")
    p.add_argument("--seed", type=int, default=20261219)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.makedirs(os.path.join(args.out, "tracks"), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    exclude = parse_exclude(args.exclude_tiles)
    q = {"score": args.score_q, "dim": args.dim_q, "size": args.size_q}
    all_cands, all_stats, thresholds = [], [], {}
    for cfg in args.config:
        sample = load_sample(cfg)
        log(f"{sample['name']}: {sample['result_dir']}")
        if sample["geometry"] is None:
            log("  frame XML not readable: tile_edge off")
        s4 = stage4_tables(sample, not args.no_decisions)
        frames = []
        for entry in sample["soma"]:
            log(f"  {entry['id']}: reading tracks")
            tr, info = channel_tracks(sample, entry, s4, q, args.edge_px)
            tr["result_dir"], tr["config_path"] = sample["result_dir"], sample["config_path"]
            tr.to_csv(os.path.join(args.out, "tracks", f"{sample['name']}_{entry['id']}.csv.gz"),
                      index=False)
            frames.append(tr)
            all_stats.append(info["stats"])
            thresholds[f"{sample['name']}/{entry['id']}"] = info["thresholds"]
            s = info["stats"]
            log(f"  {entry['id']}: {s['tracks']} tracks, {s['glia']} glia, glia_minority "
                f"{s['glia_minority']} ({s['glia_minority_pct_of_glia']}%), flip if majority "
                f"{s['glia_flip_if_majority']} ({s['glia_flip_if_majority_pct']}%)")
        cands = sample_candidates(pd.concat(frames, ignore_index=True), args.quota, args.random_frac,
                                  args.per_tile, args.per_tile_stratum, rng,
                                  exclude.get(sample["name"], ()))
        log(f"  {len(cands)} candidates")
        all_cands.append(cands)

    cands = pd.concat(all_cands, ignore_index=True)
    cands.insert(0, "cand_id", [f"h{i + 1:05d}" for i in range(len(cands))])
    cands[CANDIDATE_COLS].to_csv(os.path.join(args.out, "candidates.csv"), index=False)
    stats = pd.DataFrame(all_stats)
    stats.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as fh:
        json.dump({"argv": sys.argv[1:] if argv is None else list(argv), "args": vars(args),
                   "strata": list(STRATA), "thresholds": thresholds, "git_commit": git_commit(),
                   "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh, indent=2, default=str)

    pd.set_option("display.width", 200)
    print("\nFlag counts (all tracks):")
    print(stats.set_index(["sample", "channel"])[[f"n_{s}" for s in STRATA]].T.to_string())
    print("\nCandidates per stratum:")
    print(cands.pivot_table(index="stratum", columns="sample", values="cand_id",
                            aggfunc="count", fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

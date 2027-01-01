"""Compare YOLO models on the 3D ground truth: a small pipeline run only in the GT blocks.

Instead of reading tracks from a full sample run, every model goes through the same short
chain in each reviewed block, so the models differ only by their weights:

  2D detection     YOLO on the block's full tile slices, with the worker's sliding window
                   (src/core/yolo_slice.py: same normalisation, 512 / 384 patches, model
                   NMS), run only on the patches overlapping the crop (+ --margin px), for
                   the crop's layers +- --z-pad (so tracks crossing the crop's top and
                   bottom link as in the sample run)
  [cut-box rule]   optional: drop boxes cut by a patch edge that have a full box of the same
                   cell (src/core/patch_cut_nms.py), before the NMS
  per-tile NMS     per class, stitcher.stitchDetection (IoU 0.4), as in worker.py
  2-exposure fusion  stitcher.fuse_dual_intensity_2d with the channel's fusion_iou_thresh
                   (GFP + GFP2 / GFPhi; both exposures use the same channel shift in the
                   pipeline, so raw tile pixels are the same frame)
  z linking        z_linker.link_tracks with the sample config's Stage 3 soma settings
                   (stage3_link_params(config['z_linker'])['soma'])

Left out, the same for every model: the Stage 2.25 / 2.75 filters (size, aspect, area
percentile, brightness, score_min, containment NMS, patch_fragment) and stitching (blocks
lie in the tile core, which no neighbouring tile covers). Tracks are then chosen and scored
exactly like the session's own pipeline tracks (sample_blocks.select_block_tracks,
confusion.collect), so the stored pipeline tracks are scored alongside as "pipeline".

Two steps:

  detect (GPU, on the HPC): one low confidence (--conf, default 0.05) per model; every
  box before the per-tile NMS is saved with its patch and score, so thresholds are
  applied later without running YOLO again (the model's own NMS and the threshold keep a
  box above t whatever happens to boxes below t; the 300-box cap per patch is checked).

      python -m src.validation.model_eval detect X:/Fengyi/TSC/validation/gt3d_eval \
          --out X:/Fengyi/TSC/validation/model_eval/01 \
          --model train6=models/train6_1009best.pt \
          --model ver4=Y:/Fengyi/MADM_training/runs/20261230_3220367/ver4/weights/best.pt \
          --model ver5=Y:/Fengyi/MADM_training/runs/20261230_3220367/ver5/weights/best.pt

  score (CPU): every model x cut-box rule (off / on) x threshold (--thresholds).

      python -m src.validation.model_eval score X:/Fengyi/TSC/validation/gt3d_eval \
          --out X:/Fengyi/TSC/validation/model_eval/01

Score outputs (in --out):
  metrics.csv            per variant (model, cut rule, threshold) and scope (channel,
                         all): counts, P / R / F1, class accuracy, per-class P / R / F1,
                         95% CIs (blocks resampled within sample x channel x stratum), and
                         the inclusion-weighted estimate
  paired_vs_reference.csv  each variant minus the reference (--reference, default the first
                         model, cut rule off, the config threshold), with paired bootstrap
                         CIs (the same resampled blocks for both)
  patch_overlap.csv      recall / precision for cells where patches overlap (x or y covered
                         by two patches) and elsewhere
  cut_boxes.csv          cut-box rule: boxes dropped, glia relabels, cut boxes kept
  outcomes.csv           one row per scored cell and variant
  pr_curves.png          precision vs recall over thresholds, one panel per scope
  summary.json           inputs and settings
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config.loader import load_config
from src.core.patch_cut_nms import CUT_DEFAULTS, cut_sides, drop_cut_boxes
from src.core.patch_grid import patch_origins
from src.core.stitcher import fuse_dual_intensity_2d, stitchDetection
from src.core.yolo_slice import yolo_settings
from src.core.z_linker import link_tracks, stage3_link_params
from src.validation.atlas import localize_config_paths, to_local
from src.validation.common import (MATCH_DEFAULTS, Z_RULES, find_sessions, load_block_meta,
                                   load_pred_tracks, load_review, load_session,
                                   metrics_from_confusion, now_iso, write_json, write_rows)
from src.validation.confusion import CI_KEYS, collect, stratum_weights
from src.validation.sample_blocks import (StackIndex, git_commit, select_block_tracks,
                                          summarize_tracks)

DETECT_COLUMNS = ["exposure", "z", "x1", "y1", "x2", "y2", "score", "label", "patch_x", "patch_y",
                  "mean"]
MAX_DET = 300                     # ultralytics predict default, as the worker uses it
DEFAULT_THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
PIPELINE = "pipeline"             # the session's stored tracks (full sample run)
RULES = ("off", "on")
COLORS = ("#257de0", "#f47230", "#00b894")   # categorical slots 1-3, in model order


# ── Sessions and blocks ─────────────────────────────────────────────────────

def session_context(session_dir: str) -> dict:
    """The sample config and tile stacks a session was sampled from."""
    session = load_session(session_dir)
    config = localize_config_paths(load_config(to_local(session["config"])))
    routing = {r["id"]: r for r in config["channels_routing"]}
    return dict(session=session, config=config, routing=routing, stacks={})


def stack(ctx: dict, dir_key: str) -> StackIndex:
    if dir_key not in ctx["stacks"]:
        ctx["stacks"][dir_key] = StackIndex(ctx["config"]["paths"][dir_key])
    return ctx["stacks"][dir_key]


def scored_blocks(session_dir: str) -> list[str]:
    """Blocks with a blind-mode review marked reviewed (what confusion scores here)."""
    out = []
    for entry in load_session(session_dir)["blocks"]:
        review = load_review(session_dir, entry["block_id"])
        if review.get("status") == "reviewed" and review.get("mode") == "blind":
            out.append(entry["block_id"])
    return out


def block_plan(meta: dict, n_slices: int, z_pad: int, margin: int) -> dict:
    """Crop (tile pixels / stack indices, half-open), layers to detect, patch region."""
    o, (nz, ny, nx) = meta["origin"], meta["shape"]
    crop = dict(x0=o["x"], x1=o["x"] + nx, y0=o["y"], y1=o["y"] + ny, z0=o["z"], z1=o["z"] + nz)
    return dict(crop=crop, z0=max(0, crop["z0"] - z_pad), z1=min(n_slices, crop["z1"] + z_pad),
                region=(crop["x0"] - margin, crop["y0"] - margin, crop["x1"] + margin,
                        crop["y1"] + margin))


def exposure_files(ctx: dict, meta: dict) -> list[list[str]]:
    """Slice files of the block's tile: [main exposure] or [main, second exposure];
    checked against the slices the block was cut from."""
    route = ctx["routing"][meta["channel"]]
    keys = [route["dir_key"]]
    if route.get("double_exposure"):
        keys.append(route["second_intensity_dir_key"])
    lists = [stack(ctx, key).files(meta["tile"]) for key in keys]
    o = meta["origin"]["z"]
    names = [os.path.basename(f) for f in lists[0][o:o + len(meta["slice_files"])]]
    if names != meta["slice_files"]:
        raise ValueError(f"{meta['block_id']}: tile slices differ from the block's slice list")
    for other in lists[1:]:
        if [os.path.basename(f) for f in other] != [os.path.basename(f) for f in lists[0]]:
            raise ValueError(f"{meta['block_id']}: exposures have different slice lists")
    return lists


# ── detect ──────────────────────────────────────────────────────────────────

def parse_models(items: list[str]) -> dict:
    models = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--model wants name=path, got {item!r}")
        if name == PIPELINE or name in models:
            raise SystemExit(f"model name {name!r} is reserved or repeated")
        path = to_local(path)
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        if not os.path.isfile(path):
            raise SystemExit(f"{path}: no such model file")
        models[name] = path
    return models


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def box_means(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Mean raw intensity in each box, rounded and clipped like worker.py."""
    height, width = image.shape[:2]
    out = np.zeros(len(boxes))
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1r, x2r = max(0, int(round(x1))), min(width, int(round(x2)))
        y1r, y2r = max(0, int(round(y1))), min(height, int(round(y2)))
        if y2r > y1r and x2r > x1r:
            out[i] = float(image[y1r:y2r, x1r:x2r].mean())
    return out


def detect_block(models: dict, settings: dict, device, files: list[list[str]], plan: dict,
                 conf: float) -> tuple[dict, dict]:
    """{model: candidates DataFrame} for one block, and {model: patches at the box cap}."""
    import cv2
    from src.core.yolo_slice import yolo_slice_candidates

    images = {}
    for exposure, paths in enumerate(files):
        for z in range(plan["z0"], plan["z1"]):
            image = cv2.imread(paths[z], cv2.IMREAD_ANYDEPTH)
            if image is None:
                raise OSError(f"cannot read {paths[z]}")
            if image.ndim == 3:
                image = image[:, :, 0]
            images[exposure, z] = image
    out, capped = {}, {}
    for name, model in models.items():
        parts, n_capped = [], 0
        for (exposure, z), image in images.items():
            if not image.any():       # padding slice: the worker skips it
                continue
            det = yolo_slice_candidates(model, image, settings, device, conf=conf,
                                        region=plan["region"])
            if not len(det):
                continue
            _, counts = np.unique(det[:, 6:8], axis=0, return_counts=True)
            n_capped += int((counts >= MAX_DET).sum())
            frame = pd.DataFrame(det, columns=DETECT_COLUMNS[2:10])
            frame.insert(0, "z", z)
            frame.insert(0, "exposure", exposure)
            frame["mean"] = box_means(image, det[:, :4])
            parts.append(frame)
        out[name] = (pd.concat(parts, ignore_index=True) if parts
                     else pd.DataFrame(columns=DETECT_COLUMNS))
        capped[name] = n_capped
    return out, capped


def detect_dir(out: str, sample: str, block_id: str) -> str:
    return os.path.join(out, "detect", sample, block_id)


def run_detect(args):
    models = parse_models(args.model)
    os.makedirs(os.path.join(args.out, "detect"), exist_ok=True)
    manifest_path = os.path.join(args.out, "detect", "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    settings_now = dict(conf=args.conf, z_pad=args.z_pad, margin=args.margin)
    if manifest and manifest.get("settings") != settings_now:
        raise SystemExit(f"{args.out} was detected with {manifest.get('settings')}; use another --out")
    known = manifest.get("models", {})
    digests = {}
    for name, path in models.items():
        digests[name] = sha256(path)
        if name in known and known[name]["sha256"] != digests[name]:
            raise SystemExit(f"model {name!r} in {args.out} has other weights; use another name or --out")

    import torch
    from ultralytics import YOLO
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    loaded = {}
    for name, path in models.items():
        loaded[name] = YOLO(path, task="detect")
        loaded[name].model.to(device)
    print(f"[model_eval] models {list(models)} on {device}, conf {args.conf}")

    manifest = dict(settings=settings_now, created=manifest.get("created", now_iso()),
                    updated=now_iso(), git_commit=git_commit(), max_det=MAX_DET,
                    models={**known, **{n: dict(path=p, sha256=digests[n]) for n, p in models.items()}},
                    capped_patches=manifest.get("capped_patches", {}))
    sessions = find_sessions(args.sessions)
    for session_dir in sessions:
        ctx = session_context(session_dir)
        sample = ctx["session"]["sample"]
        settings = yolo_settings(ctx["config"]["detection_params"])
        blocks = scored_blocks(session_dir) if not args.all_blocks else [
            b["block_id"] for b in ctx["session"]["blocks"]]
        print(f"[model_eval] {sample}: {len(blocks)} blocks")
        for block_id in blocks:
            folder = detect_dir(args.out, sample, block_id)
            todo = {n: m for n, m in loaded.items()
                    if not os.path.isfile(os.path.join(folder, f"{n}.csv.gz"))}
            if not todo:
                continue
            meta = load_block_meta(session_dir, block_id)
            files = exposure_files(ctx, meta)
            plan = block_plan(meta, len(files[0]), args.z_pad, args.margin)
            found, capped = detect_block(todo, settings, device, files, plan, args.conf)
            os.makedirs(folder, exist_ok=True)
            for name, frame in found.items():
                path = os.path.join(folder, f"{name}.csv.gz")
                frame.to_csv(path + ".part", index=False, compression="gzip")
                os.replace(path + ".part", path)
                if capped[name]:
                    manifest["capped_patches"][f"{sample}/{block_id}/{name}"] = capped[name]
            write_json(os.path.join(folder, "plan.json"), dict(plan, tile=meta["tile"],
                                                              n_exposures=len(files)))
            write_json(manifest_path, manifest)
            print(f"[model_eval]   {block_id}: " + ", ".join(
                f"{n} {len(f)} boxes" for n, f in found.items()))
    write_json(manifest_path, manifest)
    if manifest["capped_patches"]:
        print(f"[model_eval] WARNING: patches with {MAX_DET} boxes at conf {args.conf} (boxes above "
              f"a threshold may be missing there): {manifest['capped_patches']}")
    print(f"[model_eval] detections in {os.path.join(args.out, 'detect')}")


# ── score: boxes -> tracks ──────────────────────────────────────────────────

def slice_boxes(cands: pd.DataFrame, threshold: float, rule: str, tile_hw, settings: dict,
                classes: dict, cut_params: dict, stats: dict) -> pd.DataFrame:
    """One exposure's candidates -> boxes kept by [cut-box rule +] per-class NMS, per slice."""
    rows = []
    sub = cands[cands["score"] > threshold]          # ultralytics keeps conf > threshold
    patch = (settings["xsize"], settings["ysize"])
    for z, group in sub.groupby("z", sort=True):
        det = group[["x1", "y1", "x2", "y2", "score", "label", "patch_x", "patch_y"]].to_numpy(float)
        means = group["mean"].to_numpy(float)
        cut = cut_sides(det[:, :4], det[:, 6:8], tile_hw, patch, settings["step"],
                        cut_params["edge_tol"]).any(axis=1)
        if rule == "on":
            kept, winner, _ = drop_cut_boxes(det, tile_hw, patch, settings["step"], cut_params)
            keep_rows = winner < 0
            stats["cut_dropped"] += int((~keep_rows).sum())
            stats["glia_relabel"] += int((kept[:, 5] != det[keep_rows, 5]).sum())
            det, means, cut = kept, means[keep_rows], cut[keep_rows]
        for label in np.unique(det[:, 5]):
            pos = np.flatnonzero(det[:, 5] == label)
            _, picked, _ = stitchDetection(det[pos, :5], return_trace=True)
            for k in picked:
                i = pos[k]
                stats["cut_kept"] += int(cut[i])
                stats["boxes"] += 1
                rows.append(dict(x1=det[i, 0], y1=det[i, 1], x2=det[i, 2], y2=det[i, 3],
                                 score=det[i, 4], mean=means[i], z=int(z),
                                 **{"class": classes.get(str(int(det[i, 5])), "unknown")}))
    out = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2", "class", "score", "mean", "z"])
    out.insert(0, "slice_name", out["z"].astype(str))
    return out


def block_tracks(cands: pd.DataFrame, n_exposures: int, threshold: float, rule: str, ctx: dict,
                 meta: dict, crop: dict, stats: dict) -> list[dict]:
    """Tracks shown in the block, in load_pred_tracks' format."""
    config = ctx["config"]
    dp = config["detection_params"]
    settings = yolo_settings(dp)
    classes = config.get("model_classes", {}).get("yolo", {"0": "neuron", "1": "glia"})
    tile_hw = tuple(ctx["session"]["tile_shape"][1:])
    route = ctx["routing"][meta["channel"]]
    per_exposure = []
    for exposure in range(n_exposures):
        boxes = slice_boxes(cands[cands["exposure"] == exposure], threshold, rule, tile_hw,
                            settings, classes, ctx["cut_params"], stats)
        boxes["detection_id"] = [f"e{exposure}:{z}:{i}" for i, z in enumerate(boxes["z"])]
        per_exposure.append(boxes)
    if n_exposures == 2:
        boxes, *_ = fuse_dual_intensity_2d(per_exposure[0], per_exposure[1],
                                          iou_thresh=route.get("fusion_iou_thresh", 0.3))
    else:
        boxes = per_exposure[0]
    if boxes.empty:
        return []
    mat = np.column_stack((boxes[["x1", "y1", "x2", "y2", "score", "mean", "class"]].to_numpy(object),
                           boxes["z"].astype(int).to_numpy(object),
                           boxes["detection_id"].astype(str).to_numpy(object),
                           np.full(len(boxes), meta["tile"], dtype=object),
                           boxes["slice_name"].astype(str).to_numpy(object)))
    link = stage3_link_params(config.get("z_linker"))["soma"]
    _, volumes = link_tracks(mat, channel_id=meta["channel"], **link)
    members = pd.DataFrame([dict(track_id=v["track_id"], z=int(d["z"]), x1=d["x1"], y1=d["y1"],
                                 x2=d["x2"], y2=d["y2"])
                            for v in volumes for d in v["member_detections"]],
                           columns=["track_id", "z", "x1", "y1", "x2", "y2"])
    tracks, members = summarize_tracks(members, {v["track_id"]: v["class"] for v in volumes})
    sel, mem = select_block_tracks(tracks, members, crop)
    by_track = defaultdict(list)
    for m in mem.itertuples(index=False):
        by_track[m.track_id].append((int(m.z), float(m.x1), float(m.y1), float(m.x2), float(m.y2)))
    out = []
    for t in sel.to_dict("records"):
        t.update({k: float(t[k]) for k in ("x1", "y1", "x2", "y2")})
        t.update({k: int(t[k]) for k in ("z", "z_min", "z_max", "n_members")})
        t["members"] = sorted(by_track[t["track_id"]])
        out.append(t)
    return out


def variant_name(model: str, rule: str, threshold) -> str:
    return PIPELINE if model == PIPELINE else f"{model}|cut_{rule}|{threshold:g}"


def tracks_for_block(job):
    """All variants' tracks of one block (run in a worker process)."""
    session_dir, block_id, out, models, thresholds, cut_params = job
    ctx = session_context(session_dir)
    ctx["cut_params"] = cut_params
    sample = ctx["session"]["sample"]
    meta = load_block_meta(session_dir, block_id)
    folder = detect_dir(out, sample, block_id)
    with open(os.path.join(folder, "plan.json"), encoding="utf-8") as handle:
        plan = json.load(handle)
    result, stats_rows = {}, []
    for model in models:
        cands = pd.read_csv(os.path.join(folder, f"{model}.csv.gz"))
        for rule in RULES:
            for threshold in thresholds:
                stats = defaultdict(int)
                name = variant_name(model, rule, threshold)
                result[name] = block_tracks(cands, plan["n_exposures"], threshold, rule, ctx,
                                            meta, plan["crop"], stats)
                stats_rows.append(dict(variant=name, sample=sample, channel=meta["channel"],
                                       block_id=block_id, **stats))
    return session_dir, block_id, result, stats_rows


# ── score: tracks -> metrics ────────────────────────────────────────────────

def overlap_flags(outcomes: list[dict], tracks: dict, settings_by_session: dict):
    """Mark each outcome row: the cell's centre (GT box, else track box) in tile pixels is
    covered by two YOLO patches in x or in y."""
    from src.validation.common import load_gt
    gt_cache = {}
    for row in outcomes:
        key = (row["session_dir"], row["block_id"])
        if key not in gt_cache:
            meta = load_block_meta(*key)
            gt_cache[key] = (meta, {c["cell_id"]: c for c in load_gt(*key) or []})
        meta, gt = gt_cache[key]
        cell = gt.get(row["gt_id"]) if row["gt_id"] else None
        if cell is None:
            cell = next(t for t in tracks[key] if t["track_id"] == row["track_id"])
        cx = (cell["x1"] + cell["x2"]) / 2 + meta["origin"]["x"]
        cy = (cell["y1"] + cell["y2"]) / 2 + meta["origin"]["y"]
        s, (height, width) = settings_by_session[row["session_dir"]]
        cover_x = sum(o <= cx < o + s["xsize"] for o in patch_origins(width, s["xsize"], s["step"]))
        cover_y = sum(o <= cy < o + s["ysize"] for o in patch_origins(height, s["ysize"], s["step"]))
        row["patch_overlap"] = cover_x >= 2 or cover_y >= 2


def scopes_of(blocks: list[dict]):
    channels = sorted({b["channel"] for b in blocks})
    scopes = [(ch, [i for i, b in enumerate(blocks) if b["channel"] == ch]) for ch in channels]
    if len(channels) > 1:
        scopes.append(("all", list(range(len(blocks)))))
    return scopes


def boot_picks(blocks: list[dict], n_boot: int, seed: int) -> list[np.ndarray]:
    """Block indices of each bootstrap replicate, resampled within sample x channel x stratum;
    the same replicates serve every variant (paired comparison)."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, block in enumerate(blocks):
        groups[block["key"]].append(i)
    groups = [np.array(v) for v in groups.values()]
    return [np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            for _ in range(n_boot)]


def ci(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if values else (None, None)


def plot_pr(metric_rows: list[dict], models: list[str], reference: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scopes = list(dict.fromkeys(r["scope"] for r in metric_rows))
    fig, axes = plt.subplots(1, len(scopes), figsize=(4.2 * len(scopes), 4.2), dpi=200,
                             sharex=True, sharey=True, squeeze=False)
    for ax, scope in zip(axes[0], scopes):
        rows = [r for r in metric_rows if r["scope"] == scope and r["estimate"] == "pooled"]
        for k, model in enumerate(models):
            for rule, style in (("off", "-"), ("on", "--")):
                line = sorted((r for r in rows if r["model"] == model and r["cut_rule"] == rule),
                              key=lambda r: r["threshold"])
                pts = [(r["recall"], r["precision"]) for r in line
                       if r["recall"] is not None and r["precision"] is not None]
                if not pts:
                    continue
                ax.plot(*zip(*pts), style, color=COLORS[k % len(COLORS)], lw=2, marker="o", ms=4,
                        label=f"{model}, cut-box rule {rule}")
                for r in line[::2]:
                    if r["recall"] is not None and r["precision"] is not None and rule == "off":
                        ax.annotate(f"{r['threshold']:g}", (r["recall"], r["precision"]), fontsize=6,
                                    color="#666666", xytext=(3, 3), textcoords="offset points")
        stored = [r for r in rows if r["model"] == PIPELINE]
        if stored and stored[0]["recall"] is not None and stored[0]["precision"] is not None:
            ax.plot(stored[0]["recall"], stored[0]["precision"], "s", color="#191919", ms=7,
                    label="stored pipeline tracks")
        ax.set_title(scope, fontsize=10, color="#191919")
        ax.set_xlabel("recall", color="#666666")
        ax.grid(color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("precision", color="#666666")
    axes[0][0].set_xlim(0, 1)
    axes[0][0].set_ylim(0, 1)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=7, frameon=False)
    fig.suptitle(f"Precision vs recall over YOLO thresholds (numbers = threshold); reference {reference}",
                 fontsize=9, color="#191919")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def run_score(args):
    with open(os.path.join(args.out, "detect", "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    models = args.models or list(manifest["models"])
    thresholds = [float(t) for t in args.thresholds]
    cut_params = {**CUT_DEFAULTS, **{k: v for k, v in dict(
        min_cover=args.cut_min_cover, align_frac=args.cut_align_frac,
        min_extend_px=args.cut_min_extend_px).items() if v is not None}}
    sessions = find_sessions(args.sessions)
    params = dict(MATCH_DEFAULTS)

    jobs, settings_by_session, conf_by_session = [], {}, {}
    for session_dir in sessions:
        ctx = session_context(session_dir)
        sample = ctx["session"]["sample"]
        settings = yolo_settings(ctx["config"]["detection_params"])
        settings_by_session[session_dir] = (settings, tuple(ctx["session"]["tile_shape"][1:]))
        conf_by_session[sample] = settings["conf_thresh"]
        for block_id in scored_blocks(session_dir):
            if not os.path.isfile(os.path.join(detect_dir(args.out, sample, block_id), "plan.json")):
                raise SystemExit(f"{sample}/{block_id} is reviewed but has no detections; run detect first")
            jobs.append((session_dir, block_id, args.out, models, thresholds, cut_params))
    confs = set(conf_by_session.values())
    reference = args.reference or variant_name(models[0], "off", confs.pop() if len(confs) == 1 else 0.15)
    print(f"[model_eval] {len(jobs)} blocks, {len(models)} models x {len(RULES)} cut rules x "
          f"{len(thresholds)} thresholds; reference {reference}")

    tracks, cut_rows = defaultdict(dict), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (session_dir, block_id, result, stats_rows) in enumerate(pool.map(tracks_for_block, jobs)):
            for name, value in result.items():
                tracks[name][(session_dir, block_id)] = value
            cut_rows.extend(stats_rows)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print(f"[model_eval]   linked {k + 1}/{len(jobs)} blocks")
    variants = [PIPELINE] + [variant_name(m, r, t) for m in models for r in RULES for t in thresholds]
    if reference not in variants:
        raise SystemExit(f"--reference {reference!r} is not one of the variants")

    scored, all_outcomes = {}, []
    for name in variants:
        loader = (load_pred_tracks if name == PIPELINE
                  else lambda s, b, name=name: tracks[name][(s, b)])
        blocks, outcomes, _, _ = collect(sessions, False, params, args.z_rule, pred_loader=loader)
        blocks = [b for b in blocks if b["mode"] == "blind"]
        keep = {(b["session_dir"], b["block_id"]) for b in blocks}
        outcomes = [o for o in outcomes if (o["session_dir"], o["block_id"]) in keep]
        overlap_flags(outcomes, tracks[name] if name != PIPELINE else {
            key: load_pred_tracks(*key) for key in keep}, settings_by_session)
        for o in outcomes:
            o["variant"] = name
        scored[name] = blocks
        all_outcomes.extend(outcomes)
    order = [(b["session_dir"], b["block_id"]) for b in scored[reference]]
    for name in variants:
        index = {(b["session_dir"], b["block_id"]): b for b in scored[name]}
        scored[name] = [index[key] for key in order]

    picks = boot_picks(scored[reference], args.bootstrap, args.seed)
    weights = stratum_weights(scored[reference])
    metric_rows, paired_rows = [], []
    for name in variants:
        model, rule, threshold = ((PIPELINE, "", None) if name == PIPELINE else
                                  (name.split("|")[0], name.split("|")[1][4:], float(name.split("|")[2])))
        mats = np.stack([b["matrix"] for b in scored[name]]).astype(float)
        ref_mats = np.stack([b["matrix"] for b in scored[reference]]).astype(float)
        for scope, members in scopes_of(scored[reference]):
            members = np.array(members)
            pooled = metrics_from_confusion(mats[members].sum(axis=0))
            base = dict(variant=name, model=model, cut_rule=rule, threshold=threshold, scope=scope,
                        n_blocks=len(members))
            row = dict(base, estimate="pooled", **pooled)
            ref = metrics_from_confusion(ref_mats[members].sum(axis=0))
            boot = defaultdict(list)
            for pick in picks:
                sub = pick[np.isin(pick, members)]
                m = metrics_from_confusion(mats[sub].sum(axis=0))
                r = metrics_from_confusion(ref_mats[sub].sum(axis=0))
                for key in CI_KEYS:
                    boot[key].append(m[key])
                    if m[key] is not None and r[key] is not None:
                        boot["d_" + key].append(m[key] - r[key])
            for key in CI_KEYS:
                row[f"{key}_ci_low"], row[f"{key}_ci_high"] = ci(boot[key])
            metric_rows.append(row)
            w = np.array([weights[b["block_id"] + "|" + b["sample"]] for b in scored[name]])
            weighted = (mats[members] * w[members, None, None]).sum(axis=0)
            metric_rows.append(dict(base, estimate="weighted", **metrics_from_confusion(weighted)))
            if name != reference:
                prow = dict(base, reference=reference)
                for key in ("precision", "recall", "f1", "class_accuracy_matched",
                            "neuron_recall", "glia_recall"):
                    d = (None if pooled[key] is None or ref[key] is None else pooled[key] - ref[key])
                    prow[f"d_{key}"] = d
                    prow[f"d_{key}_ci_low"], prow[f"d_{key}_ci_high"] = ci(boot["d_" + key])
                paired_rows.append(prow)

    overlap_rows = []
    for name in variants:
        for scope, _ in scopes_of(scored[reference]):
            for flag in (True, False):
                rows = [o for o in all_outcomes if o["variant"] == name and o["patch_overlap"] == flag
                        and (scope == "all" or o["channel"] == scope)]
                tp = sum(o["outcome"] == "TP" for o in rows)
                fp = sum(o["outcome"] == "FP" for o in rows)
                fn = sum(o["outcome"] == "FN" for o in rows)
                overlap_rows.append(dict(variant=name, scope=scope, patch_overlap=flag, tp=tp, fp=fp, fn=fn,
                                         precision=tp / (tp + fp) if tp + fp else None,
                                         recall=tp / (tp + fn) if tp + fn else None))

    cut_summary = defaultdict(lambda: defaultdict(int))
    for row in cut_rows:
        for key in ("boxes", "cut_kept", "cut_dropped", "glia_relabel"):
            cut_summary[(row["variant"], row["channel"])][key] += row.get(key, 0)
    cut_table = [dict(variant=v, channel=ch, **counts) for (v, ch), counts in sorted(cut_summary.items())]

    os.makedirs(args.out, exist_ok=True)
    columns = list(dict.fromkeys(k for row in metric_rows for k in row))
    write_rows(os.path.join(args.out, "metrics.csv"), columns, metric_rows)
    write_rows(os.path.join(args.out, "paired_vs_reference.csv"),
               list(dict.fromkeys(k for row in paired_rows for k in row)), paired_rows)
    write_rows(os.path.join(args.out, "patch_overlap.csv"),
               ["variant", "scope", "patch_overlap", "tp", "fp", "fn", "precision", "recall"], overlap_rows)
    write_rows(os.path.join(args.out, "cut_boxes.csv"),
               ["variant", "channel", "boxes", "cut_kept", "cut_dropped", "glia_relabel"], cut_table)
    write_rows(os.path.join(args.out, "outcomes.csv"),
               ["variant", "sample", "channel", "block_id", "stratum", "outcome", "gt_class", "pred_class",
                "gt_id", "track_id", "patch_overlap"], all_outcomes)
    plot_pr(metric_rows, models, reference, os.path.join(args.out, "pr_curves.png"))
    write_json(os.path.join(args.out, "summary.json"), dict(
        created=now_iso(), git_commit=git_commit(), sessions=[os.path.abspath(s) for s in sessions],
        models={m: manifest["models"][m] for m in models}, detect_settings=manifest["settings"],
        thresholds=thresholds, cut_rule=cut_params, reference=reference, z_rule=args.z_rule,
        match_params=params, bootstrap=args.bootstrap, seed=args.seed,
        config_conf_thresh=conf_by_session, n_blocks=len(order),
        capped_patches=manifest.get("capped_patches", {})))
    last_scope = scopes_of(scored[reference])[-1][0]      # "all", or the only channel
    for row in metric_rows:
        if row["estimate"] == "pooled" and row["scope"] == last_scope and (
                row["variant"] in (PIPELINE, reference) or row["threshold"] in (0.15, 0.25)):
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            print(f"[model_eval] {row['variant']:<28} TP {int(row['tp'])} FP {int(row['fp'])} "
                  f"FN {int(row['fn'])}  P {fmt(row['precision'])} R {fmt(row['recall'])} "
                  f"F1 {fmt(row['f1'])}")
    print(f"[model_eval] written to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    det = sub.add_parser("detect", help="YOLO in the GT blocks (GPU)")
    det.add_argument("sessions", nargs="+", help="Session folders, or folders holding them")
    det.add_argument("--out", required=True)
    det.add_argument("--model", action="append", required=True, help="name=weights.pt (repeat)")
    det.add_argument("--conf", type=float, default=0.05, help="Confidence kept for later thresholds")
    det.add_argument("--z-pad", type=int, default=7,
                     help="Layers detected above and below the crop (Stage 3 max_cell_z_span is 7)")
    det.add_argument("--margin", type=int, default=64, help="Patches overlapping the crop + this many px")
    det.add_argument("--device", help="e.g. cuda:0 (default: GPU if there is one)")
    det.add_argument("--all-blocks", action="store_true", help="Also blocks not reviewed yet")
    sc = sub.add_parser("score", help="Thresholds, cut-box rule, NMS, fusion, z linking, scoring (CPU)")
    sc.add_argument("sessions", nargs="+")
    sc.add_argument("--out", required=True, help="The detect step's --out")
    sc.add_argument("--models", nargs="+", help="Default: every detected model, in detection order")
    sc.add_argument("--thresholds", nargs="+", default=[str(t) for t in DEFAULT_THRESHOLDS])
    sc.add_argument("--reference", help="Variant the others are compared with, e.g. 'train6|cut_off|0.15'")
    sc.add_argument("--z-rule", choices=Z_RULES, default="exposed")
    sc.add_argument("--cut-min-cover", type=float)
    sc.add_argument("--cut-align-frac", type=float)
    sc.add_argument("--cut-min-extend-px", type=float)
    sc.add_argument("--bootstrap", type=int, default=2000)
    sc.add_argument("--seed", type=int, default=0)
    sc.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = parser.parse_args(argv)
    if args.step == "detect":
        run_detect(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()

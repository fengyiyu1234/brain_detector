"""Step 3 of the 3D ground-truth workflow: confusion matrices from reviewed blocks.

    python -m src.validation.confusion <session> [<session> ...] --out <folder>

Pools any number of sample sessions. Only blocks marked "reviewed" are scored
(unless --include-unreviewed); skipped blocks never are.
Per channel and for all channels together it writes:

  confusion_<scope>.csv / .png   rows GT (neuron, glia, no cell), columns pipeline
                                 (neuron, glia, not detected); counts
  metrics.csv                    detection precision / recall / F1 (class-agnostic),
                                 class accuracy of matched cells, per-class P/R/F1;
                                 "pooled" = plain counts with 95% bootstrap CIs
                                 (blocks resampled within sample x channel x stratum),
                                 "weighted" = strata weighted by their size in the sample
  outcomes.csv                   one row per scored cell (TP / FP / FN, classes, ids)
  per_block.csv                  counts per block
  ground_truth_3d.csv            all ground-truth cells, in raw tile coordinates
  summary.json                   inputs and parameters
  z_rule_comparison.csv          pooled counts and P/R/F1 per scope under both z rules

Which cells are scored in z (--z-rule, see src/validation/common.py): "exposed" (default)
scores every cell that shows on a layer of the scoring depth; "center" only cells whose
centre layer is in it. The other rule is computed as well, for z_rule_comparison.csv.

Edit-mode blocks are scored from the edits (kept box = TP, deleted = FP, drawn = FN);
blind-mode blocks are matched by position (see src/validation/common.py; --z-tol, and
--dist-frac / --min-radius-px for sessions without per-layer track boxes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.validation.common import (GT_COLUMNS, LABELS, MATCH_DEFAULTS, confusion, load_block_meta,
                                   Z_RULES, load_gt, load_pred_tracks, load_review, load_session,
                                   metrics_from_confusion, now_iso, score_block, write_json,
                                   write_rows)

ROW_NAMES = ["GT neuron", "GT glia", "GT no cell"]
COL_NAMES = ["Pipeline neuron", "Pipeline glia", "Not detected"]
CI_KEYS = ["precision", "recall", "f1", "class_accuracy_matched", "neuron_precision", "neuron_recall",
           "neuron_f1", "glia_precision", "glia_recall", "glia_f1"]


def collect(sessions: list[str], include_unreviewed: bool, params: dict, z_rule: str = "exposed",
            pred_loader=None):
    """Score every reviewed block. pred_loader(session_dir, block_id) -> tracks replaces
    the session's own pred_tracks.csv (src.validation.model_eval scores other models)."""
    pred_loader = pred_loader or load_pred_tracks
    blocks, outcomes, gt_rows, skipped = [], [], [], []
    for session_dir in sessions:
        session = load_session(session_dir)
        sample = session.get("sample") or os.path.basename(os.path.normpath(session_dir))
        for entry in session["blocks"]:
            block_id = entry["block_id"]
            review = load_review(session_dir, block_id)
            gt = load_gt(session_dir, block_id)
            if gt is None or review.get("status") == "skipped" or (
                    review.get("status") != "reviewed" and not include_unreviewed):
                status = review.get("status", "todo")
                reason = f": {review.get('skip_reason')}" if status == "skipped" else ""
                skipped.append(f"{sample}/{block_id} ({status}{reason})")
                continue
            meta = load_block_meta(session_dir, block_id)
            tracks = pred_loader(session_dir, block_id)
            mode = review.get("mode", "edit")
            rows = score_block(gt, tracks, meta["inner"], mode, params, z_rule)
            stratum = meta.get("stratum") or "all"
            strata = session.get("channels", {}).get(meta["channel"], {}).get("strata", {})
            key = (sample, meta["channel"], stratum)
            info = dict(sample=sample, session_dir=session_dir, channel=meta["channel"],
                        block_id=block_id, stratum=stratum,
                        mode=mode, n_candidates=strata.get(stratum, {}).get("n_candidates"), key=key,
                        n_sampled=strata.get(stratum, {}).get("n_sampled"),
                        inclusion_prob=meta.get("inclusion_prob"), matrix=confusion(rows))
            blocks.append(info)
            for row in rows:
                outcomes.append(dict(sample=sample, session_dir=session_dir, channel=meta["channel"],
                                     block_id=block_id,
                                     stratum=stratum, mode=mode,
                                     outcome=("TP" if row["gt_class"] != "none" and row["pred_class"] != "none"
                                              else "FN" if row["pred_class"] == "none" else "FP"), **row))
            origin = meta["origin"]
            for cell in gt:
                gt_rows.append(dict(sample=sample, channel=meta["channel"], tile=meta["tile"],
                                    block_id=block_id, mode=mode, **{k: cell[k] for k in GT_COLUMNS},
                                    tile_x1=cell["x1"] + origin["x"], tile_y1=cell["y1"] + origin["y"],
                                    tile_x2=cell["x2"] + origin["x"], tile_y2=cell["y2"] + origin["y"],
                                    tile_z=cell["z"] + origin["z"],
                                    slice_file=meta["slice_files"][cell["z"]]
                                    if 0 <= cell["z"] < len(meta["slice_files"]) else ""))
    return blocks, outcomes, gt_rows, skipped


def stratum_weights(blocks: list[dict]) -> dict:
    """Weight per block, to estimate the whole sample.

    Blocks with an inclusion probability (PPS sampling): 1 / probability, scaled up by
    sampled / reviewed blocks of the stratum. Older sessions: stratum size / reviewed blocks
    of the stratum (1 when sizes are unknown)."""
    reviewed = defaultdict(int)
    for block in blocks:
        reviewed[block["key"]] += 1
    out = {}
    for block in blocks:
        key = block["block_id"] + "|" + block["sample"]
        if block.get("inclusion_prob"):
            scale = (block["n_sampled"] or reviewed[block["key"]]) / reviewed[block["key"]]
            out[key] = scale / block["inclusion_prob"]
        else:
            out[key] = (block["n_candidates"] / reviewed[block["key"]]) if block["n_candidates"] else 1.0
    return out


def bootstrap(blocks: list[dict], n_boot: int, seed: int) -> dict:
    """Percentile 95% CIs of the pooled metrics, resampling blocks within their stratum."""
    if not blocks or n_boot <= 0:
        return {}
    rng = np.random.default_rng(seed)
    mats = np.stack([b["matrix"] for b in blocks]).astype(float)
    groups = defaultdict(list)
    for i, block in enumerate(blocks):
        groups[block["key"]].append(i)
    groups = [np.array(v) for v in groups.values()]
    values = defaultdict(list)
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        metrics = metrics_from_confusion(mats[pick].sum(axis=0))
        for key in CI_KEYS:
            if metrics[key] is not None:
                values[key].append(metrics[key])
    return {key: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for key, v in values.items() if len(v) >= 0.9 * n_boot}


def plot_confusion(mat: np.ndarray, title: str, path_png: str, metrics: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=200)
    shown = mat.astype(float).copy()
    shown[2, 2] = np.nan
    ax.imshow(np.ma.masked_invalid(shown), cmap="Blues", vmin=0, vmax=max(1, np.nanmax(shown)))
    for r in range(3):
        for c in range(3):
            if r == 2 and c == 2:
                ax.text(c, r, "-", ha="center", va="center", color="#555555", fontsize=11)
                continue
            value = int(mat[r, c])
            dark = value > 0.6 * max(1, np.nanmax(shown))
            ax.text(c, r, str(value), ha="center", va="center", fontsize=11,
                    color="white" if dark else "#1a1a1a")
    ax.set_xticks(range(3), COL_NAMES, fontsize=8)
    ax.set_yticks(range(3), ROW_NAMES, fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"

    ax.set_title(f"{title}\nprecision {fmt(metrics['precision'])}, recall {fmt(metrics['recall'])}, "
                 f"F1 {fmt(metrics['f1'])}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path_png)
    fig.savefig(os.path.splitext(path_png)[0] + ".pdf")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", help="Session folders (one per sample)")
    parser.add_argument("--out", help="Output folder (default: <first session>/evaluation)")
    parser.add_argument("--include-unreviewed", action="store_true",
                        help="Also score blocks that were opened but not marked reviewed")
    parser.add_argument("--z-tol", type=int, default=MATCH_DEFAULTS["z_tol"],
                        help="Blind mode: GT layer may lie this many layers outside the track's z range")
    parser.add_argument("--dist-frac", type=float, default=MATCH_DEFAULTS["dist_frac"],
                        help="Blind mode: max xy centre distance as a fraction of the GT box size")
    parser.add_argument("--min-radius-px", type=float, default=MATCH_DEFAULTS["min_radius_px"])
    parser.add_argument("--z-rule", choices=Z_RULES, default="exposed",
                        help="exposed: cells showing on any layer of the scoring depth (default); "
                             "center: only cells whose centre layer is in it")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap replicates (0 = none)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    params = dict(z_tol=args.z_tol, dist_frac=args.dist_frac, min_radius_px=args.min_radius_px)
    out = args.out or os.path.join(args.sessions[0], "evaluation")
    os.makedirs(out, exist_ok=True)

    blocks, outcomes, gt_rows, skipped = collect(args.sessions, args.include_unreviewed, params,
                                                 args.z_rule)
    if not blocks:
        raise SystemExit("No reviewed blocks to score")
    weights = stratum_weights(blocks)
    channels = sorted({b["channel"] for b in blocks})
    scopes = [(ch, [b for b in blocks if b["channel"] == ch]) for ch in channels]
    if len(channels) > 1:
        scopes.append(("all", blocks))

    metric_rows = []
    for scope, members in scopes:
        mat = sum(b["matrix"] for b in members)
        pooled = metrics_from_confusion(mat)
        cis = bootstrap(members, args.bootstrap, args.seed)
        row = dict(scope=scope, estimate="pooled", n_blocks=len(members),
                   n_samples=len({b["sample"] for b in members}), **pooled)
        for key, (low, high) in cis.items():
            row[f"{key}_ci_low"], row[f"{key}_ci_high"] = low, high
        metric_rows.append(row)
        weighted = sum(b["matrix"] * weights[b["block_id"] + "|" + b["sample"]] for b in members)
        metric_rows.append(dict(scope=scope, estimate="weighted", n_blocks=len(members),
                                n_samples=row["n_samples"], **metrics_from_confusion(weighted)))
        write_rows(os.path.join(out, f"confusion_{scope}.csv"), ["gt"] + COL_NAMES,
                   [dict(gt=ROW_NAMES[r], **{COL_NAMES[c]: int(mat[r, c]) for c in range(3)}) for r in range(3)])
        n_samples = row["n_samples"]
        plot_confusion(mat, f"{scope} ({n_samples} sample{'s' * (n_samples != 1)}, "
                            f"{len(members)} block{'s' * (len(members) != 1)})",
                       os.path.join(out, f"confusion_{scope}.png"), pooled)
        print(f"[confusion] {scope}: TP {int(pooled['tp'])}, FP {int(pooled['fp'])}, FN {int(pooled['fn'])}, "
              f"precision {pooled['precision']}, recall {pooled['recall']}, F1 {pooled['f1']}")

    compare_rows = []
    for rule in Z_RULES:
        rule_blocks = blocks if rule == args.z_rule else collect(
            args.sessions, args.include_unreviewed, params, rule)[0]
        rule_channels = sorted({b["channel"] for b in rule_blocks})
        rule_scopes = [(ch, [b for b in rule_blocks if b["channel"] == ch]) for ch in rule_channels]
        if len(rule_channels) > 1:
            rule_scopes.append(("all", rule_blocks))
        for scope, members in rule_scopes:
            m = metrics_from_confusion(sum(b["matrix"] for b in members))
            compare_rows.append(dict(z_rule=rule, used=rule == args.z_rule, scope=scope,
                                     n_blocks=len(members), **{k: m[k] for k in (
                                         "tp", "fp", "fn", "precision", "recall", "f1")}))
    write_rows(os.path.join(out, "z_rule_comparison.csv"),
               ["z_rule", "used", "scope", "n_blocks", "tp", "fp", "fn", "precision", "recall", "f1"],
               compare_rows)
    for row in compare_rows:
        if not row["used"]:
            print(f"[confusion] (comparison, z rule {row['z_rule']}) {row['scope']}: TP {int(row['tp'])}, "
                  f"FP {int(row['fp'])}, FN {int(row['fn'])}, precision {row['precision']}, "
                  f"recall {row['recall']}, F1 {row['f1']}")

    columns = list(dict.fromkeys(k for row in metric_rows for k in row))
    write_rows(os.path.join(out, "metrics.csv"), columns, metric_rows)
    write_rows(os.path.join(out, "outcomes.csv"),
               ["sample", "channel", "block_id", "stratum", "mode", "outcome", "gt_class", "pred_class",
                "gt_id", "track_id"], outcomes)
    write_rows(os.path.join(out, "per_block.csv"),
               ["sample", "channel", "block_id", "stratum", "mode", "weight", "tp", "fp", "fn"],
               [dict(sample=b["sample"], channel=b["channel"], block_id=b["block_id"], stratum=b["stratum"],
                     mode=b["mode"], weight=weights[b["block_id"] + "|" + b["sample"]],
                     tp=int(b["matrix"][:2, :2].sum()), fp=int(b["matrix"][2, :2].sum()),
                     fn=int(b["matrix"][:2, 2].sum())) for b in blocks])
    write_rows(os.path.join(out, "ground_truth_3d.csv"),
               ["sample", "channel", "tile", "block_id", "mode"] + GT_COLUMNS +
               ["tile_x1", "tile_y1", "tile_x2", "tile_y2", "tile_z", "slice_file"], gt_rows)
    write_json(os.path.join(out, "summary.json"), dict(
        created=now_iso(), sessions=[os.path.abspath(s) for s in args.sessions], match_params=params,
        z_rule=args.z_rule,
        bootstrap=args.bootstrap, seed=args.seed, labels=list(LABELS), n_blocks_scored=len(blocks),
        modes=sorted({b["mode"] for b in blocks}), skipped_blocks=skipped))
    if skipped:
        by_reviewer = sum("(skipped" in s for s in skipped)
        print(f"[confusion] left out {len(skipped)} blocks not marked reviewed, {by_reviewer} of them "
              "skipped by the reviewer as not judgeable (see summary.json)")
    print(f"[confusion] written to {out}")


if __name__ == "__main__":
    main()

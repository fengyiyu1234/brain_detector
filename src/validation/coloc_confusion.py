"""Step 3 of the colocalization review: weighted confusion matrices and marker rates.

    python -m src.validation.coloc_confusion <session folder> [--out <folder>] [--answers blind|final]

Scores the reviewer's last saved ("blind") answers by default. Each sample's strata are
weighted back to its own cell counts (N_h / n_h), each sample's matrix is turned into
shares of its cells, and samples are averaged so that every sample counts the same.
95% CIs: bootstrap over samples (within the scope), then over cells within each
sample's strata. Repeated items only measure the reviewer's consistency.

Writes to <session>/results (or --out):

  outcomes.csv                 one row per reviewed cell: prediction, answer, class
  confusion_<scope>.csv / .png share of cells (%) by reviewer class (rows, plus
                               'not_cell') x pipeline class (columns); scope = all,
                               each group (e.g. FF, FW) and each sample
  confusion_counts_all.csv     plain counts of reviewed cells (unweighted)
  class_metrics.csv            per scope and class: pipeline share, estimated true
                               share, precision, recall, with CIs
  marker_metrics.csv           per scope, marker and subset (all, YOLO neuron / glia
                               form, each MADM colour): sensitivity, specificity, PPV,
                               NPV, true and predicted positive rate, with CIs
  consistency.csv              agreement between repeated items, per answer field
  summary.json                 inputs, counts, options
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.validation.coloc_common import (NOT_CELL, TSC_CLASS_LABELS, bootstrap, class_metrics, class_order,
                                         load_answer, marker_metrics_from, marker_rows, now_iso,
                                         pooled_matrix, predicted_class, read_json, truth_class, write_json)


def collect(session_dir: str, which: str):
    """-> (rows by sample, populations by sample, groups, outcome rows, consistency rows, key)."""
    session = read_json(os.path.join(session_dir, "session.json"))
    key = read_json(os.path.join(session_dir, "key.json"))
    tf = list(session["tf_channels"])
    rows_by_sample = {name: [] for name in key["samples"]}
    populations = {name: info["populations"] for name, info in key["samples"].items()}
    groups = {name: info.get("group") for name, info in key["samples"].items()}
    outcomes, answers = [], {}
    for entry in session["items"]:
        item_id = entry["item_id"]
        item = key["items"][item_id]
        record = load_answer(session_dir, item_id)
        if not record or record.get("status") != "done":
            continue
        answer = record.get("blind") if which == "blind" else record.get("answer")
        if answer is None:
            continue
        answers[item_id] = answer
        if item.get("repeat_of"):
            continue
        truth = truth_class(answer, tf)
        pred = predicted_class(item, tf)
        final = record.get("answer") or {}
        # Answer held when the pipeline was first shown (older records: the blind answer,
        # which was frozen then).
        before = record.get("pre_reveal") or (record.get("blind") if record.get("revealed") else None)
        changed = before is not None and truth_class(before, tf) != truth_class(final, tf)
        outcomes.append(dict(item_id=item_id, sample=item["sample"], group=item.get("group"),
                             stratum=item["stratum"], coloc_id=item["coloc_id"], tile=item["tile"],
                             pipeline_class=item["cell_class"], predicted=pred, form=item["form"],
                             color=item["color"], cell=answer.get("cell"),
                             **{f"reviewer_{c}": answer["markers"].get(c) for c in tf},
                             **{f"pipeline_{c}": "+" if item["tf"][c] else "-" for c in tf},
                             morphology=answer.get("morphology"), truth=truth or "",
                             agrees=(truth == pred) if truth else "", revealed=bool(record.get("revealed")),
                             changed_after_reveal=changed, seconds=round(float(record.get("seconds") or 0), 1),
                             note=answer.get("note", "")))
        if answer.get("cell") in ("one", "not_cell"):
            rows_by_sample[item["sample"]].append(dict(
                stratum=item["stratum"], truth=truth, pred=pred, form=item["form"], color=item["color"],
                # A false cell has no marker truth: it counts in the class matrix only.
                truth_markers=answer["markers"] if answer.get("cell") == "one" else {},
                pred_tf=item["tf"]))
    consistency = []
    for item_id, item in key["items"].items():
        source = item.get("repeat_of")
        if source and item_id in answers and source in answers:
            a, b = answers[source], answers[item_id]
            fields = {"cell": (a.get("cell"), b.get("cell")), "class": (truth_class(a, tf), truth_class(b, tf))}
            for c in tf:
                fields[c] = (a["markers"].get(c), b["markers"].get(c))
            consistency.append(dict(item=item_id, original=source,
                                    **{f: int(x == y) for f, (x, y) in fields.items()}))
    return rows_by_sample, populations, groups, outcomes, consistency, session, key


def write_csv(path, rows, columns=None):
    columns = columns or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_matrix(mat, truth_labels, pred_labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.3 * len(pred_labels) + 2.5, 1.0 * len(truth_labels) + 2), dpi=200)
    shown = 100 * mat
    ax.imshow(shown, cmap="Blues", vmin=0, vmax=max(shown.max(), 1e-9))
    for r in range(len(truth_labels)):
        for c in range(len(pred_labels)):
            ax.text(c, r, f"{shown[r, c]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if shown[r, c] > shown.max() / 2 else "black")
    name = lambda c: TSC_CLASS_LABELS.get(c, c).replace(", ", ",\n").replace(" (", "\n(")
    ax.set_xticks(range(len(pred_labels)), [name(c) for c in pred_labels], fontsize=6, rotation=30, ha="right")
    ax.set_yticks(range(len(truth_labels)), [name(c) if c != NOT_CELL else "not a cell" for c in truth_labels],
                  fontsize=6)
    ax.set_xlabel("pipeline")
    ax.set_ylabel("reviewer")
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session")
    parser.add_argument("--out", help="Output folder (default: <session>/results)")
    parser.add_argument("--answers", choices=("blind", "final"), default="blind",
                        help="Score the answer last saved with Enter (default) or the last edit, saved or not")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = args.out or os.path.join(args.session, "results")
    os.makedirs(out, exist_ok=True)

    rows_by_sample, populations, groups, outcomes, consistency, session, key = collect(args.session, args.answers)
    tf = list(session["tf_channels"])
    pred_labels = class_order(tf)
    truth_labels = pred_labels + [NOT_CELL]
    decided = {s: [r for r in rows if r["truth"] is not None] for s, rows in rows_by_sample.items()}
    soma = list(session["soma_channels"])
    colors = sorted({r["color"] for rows in rows_by_sample.values() for r in rows})

    scopes = {"all": [s for s in decided if decided[s]]}
    for g in sorted({g for g in groups.values() if g}):
        scopes[g] = [s for s in decided if groups[s] == g and decided[s]]
    for s in decided:
        if decided[s]:
            scopes[s] = [s]

    write_csv(os.path.join(out, "outcomes.csv"), outcomes)
    counts = np.zeros((len(truth_labels), len(pred_labels)), dtype=int)
    for rows in decided.values():
        for r in rows:
            counts[truth_labels.index(r["truth"]), pred_labels.index(r["pred"])] += 1
    write_csv(os.path.join(out, "confusion_counts_all.csv"),
              [dict(reviewer=t, **{p: int(counts[i, j]) for j, p in enumerate(pred_labels)})
               for i, t in enumerate(truth_labels)], ["reviewer"] + pred_labels)

    subsets = {"all": None, "form=neuron": lambda r: r["form"] == "neuron",
               "form=glia": lambda r: r["form"] == "glia"}
    subsets.update({f"color={c}": (lambda r, c=c: r["color"] == c) for c in colors})

    def class_stat(draw):
        mat = pooled_matrix(draw, truth_labels, pred_labels, populations)
        return {f"{m['cls']}|{k}": m[k] for m in class_metrics(mat, truth_labels, pred_labels)
                for k in ("predicted_share", "true_share", "precision", "recall")}

    def marker_stat(draw):
        values = {}
        for ch in tf:
            per = {k: marker_rows(v, ch) for k, v in draw.items()}
            for name, keep in subsets.items():
                mat = pooled_matrix(per, ["+", "-"], ["+", "-"], populations, keep)
                for k, v in marker_metrics_from(mat).items():
                    values[f"{ch}|{name}|{k}"] = v
        return values

    class_out, marker_out = [], []
    for scope, names in scopes.items():
        if not names:
            continue
        sub = {s: decided[s] for s in names}
        sub_all = {s: rows_by_sample[s] for s in names}
        mat = pooled_matrix(sub, truth_labels, pred_labels, populations)
        write_csv(os.path.join(out, f"confusion_{scope}.csv"),
                  [dict(reviewer=t, **{p: round(100 * mat[i, j], 3) for j, p in enumerate(pred_labels)})
                   for i, t in enumerate(truth_labels)], ["reviewer"] + pred_labels)
        n_cells = sum(len(v) for v in sub.values())
        plot_matrix(mat, truth_labels, pred_labels,
                    f"{scope}: % of cells ({len(names)} samples, {n_cells} reviewed cells)",
                    os.path.join(out, f"confusion_{scope}.png"))
        boot = len(names) > 1 and args.n_boot > 0
        ci = bootstrap(sub, class_stat, args.n_boot, args.seed) if boot else {}
        for m in class_metrics(mat, truth_labels, pred_labels):
            row = dict(scope=scope, n_samples=len(names), cls=m["cls"],
                       n_reviewed=sum(r["pred"] == m["cls"] for v in sub.values() for r in v))
            for k in ("predicted_share", "true_share", "precision", "recall"):
                row[k] = m[k]
                row[f"{k}_low"], row[f"{k}_high"] = ci.get(f"{m['cls']}|{k}", (np.nan, np.nan))
            class_out.append(row)
        mci = bootstrap(sub_all, marker_stat, args.n_boot, args.seed) if boot else {}
        point = marker_stat(sub_all)
        for ch in tf:
            for name in subsets:
                row = dict(scope=scope, marker=ch, subset=name,
                           n_reviewed=sum(1 for v in sub_all.values() for r in marker_rows(v, ch)
                                          if subsets[name] is None or subsets[name](r)))
                for k in ("sensitivity", "specificity", "ppv", "npv", "true_rate", "predicted_rate"):
                    row[k] = point.get(f"{ch}|{name}|{k}", np.nan)
                    row[f"{k}_low"], row[f"{k}_high"] = mci.get(f"{ch}|{name}|{k}", (np.nan, np.nan))
                marker_out.append(row)
        print(f"[coloc] {scope}: {n_cells} reviewed cells from {len(names)} samples")

    write_csv(os.path.join(out, "class_metrics.csv"), class_out)
    write_csv(os.path.join(out, "marker_metrics.csv"), marker_out)
    write_csv(os.path.join(out, "consistency.csv"), consistency)
    agree = {f: float(np.mean([c[f] for c in consistency])) for f in (consistency[0] if consistency else {})
             if f not in ("item", "original")}
    n_items = sum(1 for it in key["items"].values() if not it.get("repeat_of"))
    write_json(os.path.join(out, "summary.json"), dict(
        created=now_iso(), session=os.path.abspath(args.session), answers=args.answers, n_boot=args.n_boot,
        items=n_items, reviewed=len(outcomes), decided=sum(len(v) for v in decided.values()),
        undecided=len(outcomes) - sum(len(v) for v in decided.values()),
        revealed=sum(1 for o in outcomes if o["revealed"]),
        changed_after_reveal=sum(1 for o in outcomes if o["changed_after_reveal"]),
        repeat_agreement=agree, soma_channels=soma, tf_channels=tf, region=key.get("region")))
    print(f"[coloc] results written to {out}")


if __name__ == "__main__":
    main()

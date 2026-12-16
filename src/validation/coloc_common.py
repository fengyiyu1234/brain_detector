"""Shared code for the colocalization review (single Stage 4 cells, hidden predictions).

Workflow (see sample_coloc.py, coloc_review.py, coloc_confusion.py):

  1. sample_coloc   draws cells per sample, stratified by the predicted TF-marker
                    combination x YOLO soma form (optionally x MADM colour), and
                    exports a 4-channel crop around each cell.
  2. coloc_review   one cell at a time; the reviewer answers what is visible:
                    is it one cell, each TF marker +/-/?, and, for TF-negative cells,
                    the morphology. The pipeline's answer stays hidden until the
                    reviewer's own answer is complete; the answer last saved is the
                    "blind" one that is scored, and the answer held when the pipeline
                    was first shown is kept as "pre_reveal".
  3. coloc_confusion  weighted confusion matrices (each sample's strata weighted
                    back to its cell counts; every sample counts the same) with
                    bootstrap CIs over samples and over cells within strata.

Session folder:

    session.json            options, display channels, item order (no sample names)
    key.json                item -> sample, group, stratum, coloc id, pipeline class;
                            per sample: stratum sizes (population) and sample sizes
    items/<cell>/image_<channel>.tif   crops (Z, Y, X), aligned to the stitching frame
    items/<cell>/meta.json  soma boxes in crop coordinates, display contrast
    items/<cell>/pipeline.json  pipeline class and matched TF boxes (shown on reveal)
    answers/<item>.json     written by the review GUI (a repeat item shares its
                            original's folder, but has its own answer)
"""
from __future__ import annotations

import itertools
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np

from src.utils.markers import channel_marker, split_class

FORMS = ("neuron", "glia")
CELL_STATES = ("one", "not_cell", "several", "unclear")
CELL_LABELS = {"one": "one cell", "not_cell": "not a cell", "several": "2+ cells", "unclear": "unclear"}
MARK_STATES = ("+", "-", "?")
MORPH_STATES = ("glia", "neuron", "?")

# The five TSC classes (Registration_ants stats/tsc_ctx/common.type_4ch).
TSC_CLASSES = ("astro", "oligo", "progenitor", "glia_neg", "non_glia")
TSC_CLASS_LABELS = {"astro": "Astro (Sox9+ Olig2-)", "oligo": "Oligo (Sox9- Olig2+)",
                    "progenitor": "Progenitor (Sox9+ Olig2+)", "glia_neg": "Glia, Sox9- Olig2-",
                    "non_glia": "Non-glia, Sox9- Olig2-"}
NOT_CELL = "not_cell"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_json(path: str, value) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str, default=None):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Pipeline classes and strata ─────────────────────────────────────────────

def parse_cell_class(cls: str, soma_channels, tf_channels) -> dict:
    """'neuron_GFP_Olig2_RFP_Sox9' -> form, colour, {tf: 0/1}."""
    base, markers = split_class(cls)
    marks = set(markers)
    if base not in FORMS:
        raise ValueError(f"unexpected cell class {cls!r}")
    colour = "+".join(c for c in soma_channels if channel_marker(c) in marks)
    if not colour:
        raise ValueError(f"cell class {cls!r} has no soma channel")
    return dict(form=base, color=colour,
                tf={c: int(channel_marker(c) in marks) for c in tf_channels})


def marker_combo(tf: dict) -> str:
    """{'Sox9': 1, 'Olig2': 0} -> 'Sox9+Olig2-' (channel order kept)."""
    return "".join(f"{c}{'+' if v else '-'}" for c, v in tf.items())


def stratum_key(form: str, tf: dict, color: str | None = None) -> str:
    key = f"{form}|{marker_combo(tf)}"
    return f"{key}|{color}" if color else key


def all_strata(tf_channels, colors=None) -> list[str]:
    combos = [dict(zip(tf_channels, bits)) for bits in itertools.product((1, 0), repeat=len(tf_channels))]
    keys = [stratum_key(f, c) for f in FORMS for c in combos]
    if colors:
        keys = [f"{k}|{col}" for k in keys for col in colors]
    return keys


def allocation_for(key: str, allocation: dict) -> int:
    """Cells to draw from a stratum: the most specific matching entry wins.

    allocation: {"default": 10, "neuron|Sox9-Olig2-": 30, ...}; an entry matches a
    stratum whose key equals it or starts with it followed by '|'.
    """
    best, best_len = allocation.get("default", 0), -1
    for pattern, n in allocation.items():
        if pattern == "default":
            continue
        if (key == pattern or key.startswith(pattern + "|")) and len(pattern) > best_len:
            best, best_len = n, len(pattern)
    return int(best)


def systematic_sample(n_population: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices into a sorted population: every cell has probability n / N, and the
    draw spreads evenly along the sort order (tile, depth, position)."""
    if n <= 0 or n_population <= 0:
        return np.zeros(0, dtype=int)
    if n >= n_population:
        return np.arange(n_population)
    step = n_population / n
    start = rng.uniform(0, step)
    return np.minimum(np.floor(start + step * np.arange(n)).astype(int), n_population - 1)


# ── Answers ─────────────────────────────────────────────────────────────────

def empty_answer(tf_channels, label_color=False, soma_channels=()) -> dict:
    out = {"cell": "one", "markers": {c: None for c in tf_channels}, "morphology": None, "note": ""}
    if label_color:
        out["colors"] = {c: None for c in soma_channels}
    return out


def needs_morphology(answer: dict) -> bool:
    """Morphology decides glia vs non-glia only for a cell with every TF marker negative."""
    marks = answer.get("markers") or {}
    return answer.get("cell") == "one" and bool(marks) and all(v == "-" for v in marks.values())


def answer_complete(answer: dict) -> bool:
    if answer.get("cell") not in CELL_STATES:
        return False
    if answer["cell"] != "one":
        return True
    if any(v not in MARK_STATES for v in (answer.get("markers") or {}).values()):
        return False
    if needs_morphology(answer) and answer.get("morphology") not in MORPH_STATES:
        return False
    if any(v not in MARK_STATES for v in (answer.get("colors") or {}).values()):
        return False
    return True


def answer_path(session_dir: str, item_id: str) -> str:
    return os.path.join(session_dir, "answers", f"{item_id}.json")


def load_answer(session_dir: str, item_id: str) -> dict | None:
    return read_json(answer_path(session_dir, item_id))


def save_answer(session_dir: str, item_id: str, record: dict) -> None:
    os.makedirs(os.path.join(session_dir, "answers"), exist_ok=True)
    write_json(answer_path(session_dir, item_id), record)


# ── Truth / prediction classes ──────────────────────────────────────────────

def tsc_class(form: str, sox9: int, olig2: int) -> str:
    if sox9 and olig2:
        return "progenitor"
    if sox9:
        return "astro"
    if olig2:
        return "oligo"
    return "glia_neg" if form == "glia" else "non_glia"


def predicted_class(item: dict, tf_channels) -> str:
    """Class the pipeline gave the cell: TSC five classes when the panel is Sox9 + Olig2,
    else '<form>|<marker combo>' for TF-negative cells and '<marker combo>' otherwise."""
    tf = item["tf"]
    if set(tf_channels) == {"Sox9", "Olig2"}:
        return tsc_class(item["form"], tf["Sox9"], tf["Olig2"])
    if any(tf.values()):
        return marker_combo(tf)
    return f"{item['form']}|{marker_combo(tf)}"


def truth_class(answer: dict, tf_channels) -> str | None:
    """Reviewer's class; NOT_CELL for a false cell; None when it cannot be decided."""
    if answer.get("cell") == "not_cell":
        return NOT_CELL
    if answer.get("cell") != "one":
        return None
    marks = answer.get("markers") or {}
    if any(marks.get(c) not in ("+", "-") for c in tf_channels):
        return None
    tf = {c: int(marks[c] == "+") for c in tf_channels}
    if any(tf.values()):
        form = "neuron"   # not used for TF-positive classes
    else:
        morph = answer.get("morphology")
        if morph not in FORMS:
            return None
        form = morph
    return predicted_class({"form": form, "tf": tf}, tf_channels)


def class_order(tf_channels) -> list[str]:
    if set(tf_channels) == {"Sox9", "Olig2"}:
        return list(TSC_CLASSES)
    combos = [dict(zip(tf_channels, bits)) for bits in itertools.product((1, 0), repeat=len(tf_channels))]
    pos = [marker_combo(c) for c in combos if any(c.values())]
    neg = marker_combo({c: 0 for c in tf_channels})
    return pos + [f"glia|{neg}", f"neuron|{neg}"]


# ── Weighted estimates ──────────────────────────────────────────────────────

def stratum_weights(rows, populations) -> list[float]:
    """Cells each reviewed row stands for in its sample: N_h / n_h of its stratum.

    rows: one sample's rows usable for the analysis at hand (cells the reviewer could
    not decide are left out, i.e. assumed to be like the decided cells of their stratum).
    """
    counts = defaultdict(int)
    for r in rows:
        counts[r["stratum"]] += 1
    return [populations.get(r["stratum"], 0) / counts[r["stratum"]] for r in rows]


def weighted_matrix(rows, truth_labels, pred_labels, populations, keep=None) -> np.ndarray:
    """Estimated share of one sample's cells in each (truth, prediction) pair.

    rows: dicts with 'stratum', 'truth', 'pred'. Weights come from all rows; keep
    (row -> bool) then restricts the matrix to a subset (e.g. one MADM colour), whose
    shares are of that subset. Strata without a reviewed row are not covered.
    """
    ti = {t: i for i, t in enumerate(truth_labels)}
    pi = {p: i for i, p in enumerate(pred_labels)}
    mat = np.zeros((len(truth_labels), len(pred_labels)))
    for r, w in zip(rows, stratum_weights(rows, populations)):
        if keep is None or keep(r):
            mat[ti[r["truth"]], pi[r["pred"]]] += w
    total = mat.sum()
    return mat / total if total else mat


def pooled_matrix(rows_by_sample: dict, truth_labels, pred_labels, populations_by_sample, keep=None) -> np.ndarray:
    """Mean of the samples' share matrices: every sample counts the same.

    Keys of rows_by_sample are sample names, or (sample name, draw index) in a bootstrap.
    """
    mats = []
    for key, rows in rows_by_sample.items():
        name = key[0] if isinstance(key, tuple) else key
        mat = weighted_matrix(rows, truth_labels, pred_labels, populations_by_sample[name], keep)
        if mat.sum():
            mats.append(mat)
    return np.mean(mats, axis=0) if mats else np.zeros((len(truth_labels), len(pred_labels)))


def class_metrics(mat: np.ndarray, truth_labels, pred_labels) -> list[dict]:
    """Per class: share predicted, estimated true share, precision (PPV), recall.

    Shares are of all predicted cells; the true share leaves out false cells
    ('not a cell'), so it is comparable with the pipeline's share of real cells.
    """
    out = []
    real = [i for i, t in enumerate(truth_labels) if t != NOT_CELL]
    real_total = mat[real].sum()
    for cls in pred_labels:
        p = pred_labels.index(cls)
        col = mat[:, p].sum()
        t = truth_labels.index(cls) if cls in truth_labels else None
        row = mat[t].sum() if t is not None else np.nan
        hit = mat[t, p] if t is not None else np.nan
        out.append(dict(cls=cls, predicted_share=col, true_share=row / real_total if real_total else np.nan,
                        precision=hit / col if col else np.nan, recall=hit / row if row else np.nan))
    return out


def marker_rows(rows, ch):
    """Rows with a decided truth for one marker, as truth/pred '+'/'-'."""
    return [dict(r, truth=r["truth_markers"][ch], pred="+" if r["pred_tf"][ch] else "-")
            for r in rows if (r.get("truth_markers") or {}).get(ch) in ("+", "-")]


def marker_metrics_from(mat: np.ndarray) -> dict:
    """2 x 2 share matrix (truth +/- by prediction +/-) -> rates."""
    tp, fn, fp, tn = mat[0, 0], mat[0, 1], mat[1, 0], mat[1, 1]
    ratio = lambda a, b: a / (a + b) if (a + b) > 0 else np.nan
    return dict(sensitivity=ratio(tp, fn), specificity=ratio(tn, fp), ppv=ratio(tp, fp), npv=ratio(tn, fn),
                true_rate=tp + fn, predicted_rate=tp + fp)


def bootstrap(rows_by_sample: dict, statistic, n_boot: int = 2000, seed: int = 0,
              level: float = 0.95) -> dict:
    """Percentile CIs: resample samples, then cells within each sample's strata.

    statistic(rows_by_sample) -> {name: value}. Returns {name: (low, high)}.
    """
    rng = np.random.default_rng(seed)
    names = list(rows_by_sample)
    if not names or n_boot <= 0:
        return {}
    strata = {s: defaultdict(list) for s in names}
    for s in names:
        for r in rows_by_sample[s]:
            strata[s][r["stratum"]].append(r)
    values = defaultdict(list)
    for _ in range(n_boot):
        draw = {}
        for k, s in enumerate(rng.choice(names, size=len(names), replace=True)):
            rows = []
            for members in strata[s].values():
                pick = rng.integers(len(members), size=len(members))
                rows.extend(members[i] for i in pick)
            draw[(s, k)] = rows
        for name, value in statistic(draw).items():
            if value is not None and np.isfinite(value):
                values[name].append(value)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {name: (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
            for name, v in values.items() if len(v) >= 0.9 * n_boot}

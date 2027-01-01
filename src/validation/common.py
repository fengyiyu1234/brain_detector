"""Shared code for 3D ground-truth review of per-channel Stage 3 tracks.

A review session (one sample) is a self-contained folder written by ``src.validation.sample_blocks``:

    session.json                        sampling parameters, strata, block list
    blocks/<block_id>/block.json        tile, crop origin (tile stack index), scoring box
    blocks/<block_id>/image.tif         uint16 crop (Z, Y, X) of the channel's raw tile
    blocks/<block_id>/image2.tif        second exposure crop (double-exposure channels only)
    blocks/<block_id>/pred_tracks.csv   one row per Stage 3 track: box on its middle layer
    blocks/<block_id>/pred_members.csv  every layer's box of those tracks (track_id, z, box)
    blocks/<block_id>/gt_cells.csv      written by the review GUI
    blocks/<block_id>/review.json       written by the review GUI

All coordinates inside a session are crop-local pixels (x, y) and crop-local slice
indices (z), so the folder can be opened from any machine.

Each cell is shown and annotated as one box on one layer (the layer where its centre is
clearest). Scoring in "edit" mode (GT made by correcting the predictions) needs no matching:
a kept prediction is a TP, a deleted one an FP, a drawn box an FN. "blind" mode (GT
drawn from scratch) matches GT and predictions geometrically, one to one: a GT box and a
track are the same cell when the GT layer is within the track's z range +- z_tol and, on
the track's layer nearest the GT layer, the GT centre lies in the track's box or the
track box's centre lies in the GT box (sessions without pred_members.csv fall back to
the middle-layer box and a centre distance).

Which cells are scored (z_rule; xy is always the box centre inside the scoring box):
  "exposed" (default): a cell is scored when it shows on any layer of the scoring depth.
      A GT box counts when its layer is in the depth (reviewers box every cell that shows
      in the depth on a layer inside it, even one whose centre lies outside); a track counts
      when any of its layers is in the depth. A matched pair counts when either side does.
  "center": only cells whose centre layer is in the depth (GT layer, track middle layer);
      an unmatched blind track at the z edge (see at_z_edge) is not a false detection.
      Kept as a comparison.
"""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime

import numpy as np

CLASSES = ("neuron", "glia")
LABELS = CLASSES + ("none",)
GT_COLUMNS = ["cell_id", "class", "x1", "y1", "x2", "y2", "z", "origin", "source_track_id",
              "uncertain"]
TRACK_COLUMNS = ["track_id", "class", "x1", "y1", "x2", "y2", "z", "z_min", "z_max", "n_members"]
MEMBER_COLUMNS = ["track_id", "z", "x1", "y1", "x2", "y2"]
Z_RULES = ("exposed", "center")
MATCH_DEFAULTS = {"z_tol": 1, "dist_frac": 0.5, "min_radius_px": 4.0}


def base_class(value) -> str:
    """'neuron_RFP' -> 'neuron'."""
    return str(value).split("_")[0]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ── Session I/O ─────────────────────────────────────────────────────────────

def load_session(session_dir: str) -> dict:
    with open(os.path.join(session_dir, "session.json"), encoding="utf-8") as handle:
        return json.load(handle)


def block_dir(session_dir: str, block_id: str) -> str:
    return os.path.join(session_dir, "blocks", block_id)


def load_block_meta(session_dir: str, block_id: str) -> dict:
    with open(os.path.join(block_dir(session_dir, block_id), "block.json"), encoding="utf-8") as handle:
        return json.load(handle)


def read_rows(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: str, columns: list[str], rows: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_json(path: str, value) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(tmp, path)


def _as_bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


def load_pred_tracks(session_dir: str, block_id: str) -> list[dict]:
    rows = read_rows(os.path.join(block_dir(session_dir, block_id), "pred_tracks.csv"))
    for row in rows:
        for key in ("x1", "y1", "x2", "y2"):
            row[key] = float(row[key])
        for key in ("z", "z_min", "z_max", "n_members"):
            row[key] = int(float(row[key]))
    members = read_rows(os.path.join(block_dir(session_dir, block_id), "pred_members.csv"))
    if members:
        by_track = {}
        for m in members:
            by_track.setdefault(m["track_id"], []).append(
                (int(float(m["z"])), float(m["x1"]), float(m["y1"]), float(m["x2"]), float(m["y2"])))
        for row in rows:
            row["members"] = sorted(by_track.get(row["track_id"], []))
    return rows


def gt_from_predictions(tracks: list[dict]) -> list[dict]:
    """Initial ground truth for edit mode: the pipeline's tracks, to be corrected."""
    return [{"cell_id": f"p{i}", "class": t["class"], "x1": t["x1"], "y1": t["y1"],
             "x2": t["x2"], "y2": t["y2"], "z": t["z"], "origin": "pred",
             "source_track_id": t["track_id"], "uncertain": False}
            for i, t in enumerate(tracks)]


def load_gt(session_dir: str, block_id: str) -> list[dict] | None:
    path = os.path.join(block_dir(session_dir, block_id), "gt_cells.csv")
    if not os.path.isfile(path):
        return None
    rows = read_rows(path)
    for row in rows:
        for key in ("x1", "y1", "x2", "y2"):
            row[key] = float(row[key])
        row["z"] = int(float(row["z"]))
        row["uncertain"] = _as_bool(row.get("uncertain", ""))
        if row["class"] not in CLASSES:
            raise ValueError(f"{path}: unknown class {row['class']!r}")
    return rows


def next_cell_number(cells: list[dict]) -> int:
    """Number for the next drawn cell's id 'a<n>': above every id in use (deleting boxes
    leaves gaps, so the count of cells is not enough)."""
    numbers = [int(str(c["cell_id"])[1:]) for c in cells
               if str(c["cell_id"])[:1] == "a" and str(c["cell_id"])[1:].isdigit()]
    return max([len(cells)] + numbers) + 1


def unique_cell_ids(cells: list[dict]) -> bool:
    """Give repeated cell ids (written by the review GUI before 2027-01-01) new ones, in
    place; True if any changed."""
    seen, changed = set(), False
    number = next_cell_number(cells)
    for cell in cells:
        if cell["cell_id"] in seen:
            cell["cell_id"] = f"a{number}"
            number += 1
            changed = True
        seen.add(cell["cell_id"])
    return changed


def save_gt(session_dir: str, block_id: str, cells: list[dict]) -> None:
    write_rows(os.path.join(block_dir(session_dir, block_id), "gt_cells.csv"), GT_COLUMNS, cells)


def load_review(session_dir: str, block_id: str) -> dict:
    path = os.path.join(block_dir(session_dir, block_id), "review.json")
    if not os.path.isfile(path):
        return {"status": "todo"}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_review(session_dir: str, block_id: str, review: dict) -> None:
    write_json(os.path.join(block_dir(session_dir, block_id), "review.json"), review)


SESSION_LIST = "sessions.txt"
REVIEW_STATUSES = ("reviewed", "in_progress", "skipped", "todo")


def is_session(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "session.json"))


def find_sessions(paths: list[str]) -> list[str]:
    """Session folders named by paths: a session folder itself, or a folder holding
    sessions (its sub-folders with a session.json, plus the folders listed one per line
    in its sessions.txt, relative paths from that folder, # comments). No duplicates."""
    out, seen = [], set()

    def add(path):
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            out.append(path)

    for path in paths:
        if is_session(path):
            add(path)
            continue
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{path}: no such folder")
        for name in sorted(os.listdir(path)):
            child = os.path.join(path, name)
            if is_session(child):
                add(child)
        listing = os.path.join(path, SESSION_LIST)
        if os.path.isfile(listing):
            with open(listing, encoding="utf-8") as handle:
                for line in handle:
                    line = line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    child = os.path.normpath(line if os.path.isabs(line) else os.path.join(path, line))
                    if not is_session(child):
                        raise FileNotFoundError(f"{listing}: {line} is not a session folder")
                    add(child)
    return out


def session_progress(session_dir: str) -> dict:
    """Review state of one session: block counts per status (all and per channel), boxes
    drawn in reviewed blocks, and the last edit time."""
    session = load_session(session_dir)
    total = dict.fromkeys(REVIEW_STATUSES, 0)
    channels, n_cells, last = {}, 0, ""
    for entry in session["blocks"]:
        review = load_review(session_dir, entry["block_id"])
        status = review.get("status", "todo")
        status = status if status in total else "todo"
        total[status] += 1
        by_ch = channels.setdefault(entry.get("channel", "?"), dict.fromkeys(REVIEW_STATUSES, 0))
        by_ch[status] += 1
        if status == "reviewed":
            n_cells += len(read_rows(os.path.join(block_dir(session_dir, entry["block_id"]),
                                                  "gt_cells.csv")))
        last = max(last, review.get("updated") or review.get("reviewed") or "")
    return dict(sample=session.get("sample") or os.path.basename(os.path.normpath(session_dir)),
                session_dir=session_dir, n_blocks=len(session["blocks"]), status=total,
                channels=channels, n_cells_reviewed=n_cells, last_edit=last)


# ── Scoring ─────────────────────────────────────────────────────────────────

def box_center(cell: dict) -> tuple[float, float, float]:
    return (cell["x1"] + cell["x2"]) / 2, (cell["y1"] + cell["y2"]) / 2, cell["z"]


def inside(cell: dict, inner: dict) -> bool:
    """Is the cell's centre in the scoring box (half-open, crop coordinates)?"""
    x, y, z = box_center(cell)
    return (inner["x0"] <= x < inner["x1"] and inner["y0"] <= y < inner["y1"]
            and inner["z0"] <= z < inner["z1"])


def inside_xy(cell: dict, inner: dict) -> bool:
    """Is the box centre inside the scoring box in x and y (half-open)?"""
    x, y, _ = box_center(cell)
    return inner["x0"] <= x < inner["x1"] and inner["y0"] <= y < inner["y1"]


def track_exposed(track: dict, inner: dict) -> bool:
    """Does the track have a layer inside the scoring depth (and its centre inside in xy)?
    Uses the per-layer boxes when the session has them, else the z range."""
    if not inside_xy(track, inner):
        return False
    if track.get("members"):
        return any(inner["z0"] <= m[0] < inner["z1"] for m in track["members"])
    return track["z_min"] < inner["z1"] and track["z_max"] >= inner["z0"]


def scored_track(track: dict, inner: dict, z_rule: str = "exposed") -> bool:
    """Is this track in the scored set (see the module docstring)?"""
    if z_rule == "exposed":
        return track_exposed(track, inner)
    if z_rule == "center":
        return inside(track, inner)
    raise ValueError(f"Unknown z_rule {z_rule!r} (use one of {Z_RULES})")


def _pair_cost(gt: dict, pred: dict, params: dict) -> float | None:
    """Normalised xy distance if a blind GT cell and a track can be the same cell."""
    if not pred["z_min"] - params["z_tol"] <= gt["z"] <= pred["z_max"] + params["z_tol"]:
        return None
    gx, gy, _ = box_center(gt)
    if pred.get("members"):
        # the track's box on its layer nearest the GT layer
        z, x1, y1, x2, y2 = min(pred["members"], key=lambda m: (abs(m[0] - gt["z"]), m[0]))
        if abs(z - gt["z"]) > params["z_tol"]:
            return None
        px, py = (x1 + x2) / 2, (y1 + y2) / 2
        gt_in_track = x1 <= gx <= x2 and y1 <= gy <= y2
        track_in_gt = gt["x1"] <= px <= gt["x2"] and gt["y1"] <= py <= gt["y2"]
        if not (gt_in_track or track_in_gt):
            return None
        scale = max(gt["x2"] - gt["x1"], gt["y2"] - gt["y1"], x2 - x1, y2 - y1, 1.0)
        return math.hypot(gx - px, gy - py) / scale
    px, py, _ = box_center(pred)
    size = ((gt["x2"] - gt["x1"]) + (gt["y2"] - gt["y1"])) / 2
    radius = max(params["min_radius_px"], params["dist_frac"] * size)
    dist = math.hypot(gx - px, gy - py)
    return dist / radius if dist <= radius else None


def match_cells(gt: list[dict], pred: list[dict], mode: str,
                params: dict | None = None) -> list[tuple[int, int]]:
    """One-to-one (gt_index, pred_index) pairs.

    edit:  a GT cell kept from a prediction is that track (source_track_id); nothing else.
    blind: minimum-cost assignment on normalised xy distance, among pairs whose GT layer
           lies within the track's z range +- z_tol and whose centres are close enough.
    """
    if mode == "edit":
        by_track = {p["track_id"]: j for j, p in enumerate(pred)}
        pairs = []
        for i, cell in enumerate(gt):
            j = by_track.get(cell.get("source_track_id") or "")
            if cell.get("origin") == "pred" and j is not None:
                pairs.append((i, j))
        if len({j for _, j in pairs}) != len(pairs):
            raise ValueError("Two GT cells point to the same predicted track")
        return pairs
    if mode != "blind":
        raise ValueError(f"Unknown review mode {mode!r}")
    from scipy.optimize import linear_sum_assignment

    params = {**MATCH_DEFAULTS, **(params or {})}
    if not gt or not pred:
        return []
    big = 1e6
    cost = np.full((len(gt), len(pred)), big)
    for i, cell in enumerate(gt):
        for j, track in enumerate(pred):
            value = _pair_cost(cell, track, params)
            if value is not None:
                cost[i, j] = value
    rows, cols = linear_sum_assignment(cost)
    return sorted((int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < big)


def at_z_edge(track: dict, inner: dict, z_tol: int) -> bool:
    """Does the track run out of the scoring box in z with its middle layer within z_tol of
    that face? Its cell's centre may then lie outside the box, where nothing is drawn."""
    return ((track["z_min"] < inner["z0"] and track["z"] - inner["z0"] < z_tol + 1)
            or (track["z_max"] >= inner["z1"] and inner["z1"] - 1 - track["z"] < z_tol + 1))


def score_block(gt: list[dict], pred: list[dict], inner: dict, mode: str,
                params: dict | None = None, z_rule: str = "exposed") -> list[dict]:
    """Outcome rows for one block: only the cells the z_rule scores (module docstring).

    gt_class / pred_class use 'none' for "no cell" / "not detected". Matching uses every
    cell of the crop; the rule only decides which outcomes count. A GT cell marked
    uncertain is a don't-care: its matched track is not counted and an unmatched
    uncertain cell is not a miss.
    exposed: a pair counts when the GT box is inside the scoring box, or its centre is
    inside in xy and the track has a layer in the depth; an unmatched track counts when
    it has a layer in the depth.
    center: a pair counts when the GT centre is inside the scoring box. Blind mode: an
    unmatched track at the z edge of the box (see at_z_edge) is not counted as a false
    detection, since only cells centred inside the box were drawn under that rule.
    """
    if z_rule not in Z_RULES:
        raise ValueError(f"Unknown z_rule {z_rule!r} (use one of {Z_RULES})")
    z_tol = {**MATCH_DEFAULTS, **(params or {})}["z_tol"]
    pairs = match_cells(gt, pred, mode, params)
    out = []
    matched_gt = {i for i, _ in pairs}
    matched_pred = {j for _, j in pairs}
    for i, j in pairs:
        g, p = gt[i], pred[j]
        counts = inside(g, inner) or (z_rule == "exposed" and inside_xy(g, inner)
                                      and track_exposed(p, inner))
        if not g["uncertain"] and counts:
            out.append(dict(gt_class=g["class"], pred_class=p["class"], gt_id=g["cell_id"],
                            track_id=p["track_id"]))
    for i, g in enumerate(gt):
        if i not in matched_gt and not g["uncertain"] and inside(g, inner):
            out.append(dict(gt_class=g["class"], pred_class="none", gt_id=g["cell_id"], track_id=""))
    for j, p in enumerate(pred):
        if j not in matched_pred and scored_track(p, inner, z_rule):
            if z_rule == "center" and mode == "blind" and at_z_edge(p, inner, z_tol):
                continue
            out.append(dict(gt_class="none", pred_class=p["class"], gt_id="", track_id=p["track_id"]))
    return out


def confusion(outcomes: list[dict]) -> np.ndarray:
    """3x3 counts, rows GT (neuron, glia, none), columns prediction (neuron, glia, none).
    The none/none cell (true negatives) is undefined for detection and stays 0."""
    mat = np.zeros((3, 3), dtype=int)
    for row in outcomes:
        mat[LABELS.index(row["gt_class"]), LABELS.index(row["pred_class"])] += 1
    return mat


def _ratio(num, den):
    return float(num / den) if den else None


def metrics_from_confusion(mat: np.ndarray) -> dict:
    """Detection and classification metrics from a 3x3 matrix (counts or weighted counts)."""
    mat = np.asarray(mat, dtype=float)
    tp, fp, fn = mat[:2, :2].sum(), mat[2, :2].sum(), mat[:2, 2].sum()
    out = dict(tp=tp, fp=fp, fn=fn,
               precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
               f1=_ratio(2 * tp, 2 * tp + fp + fn),
               class_accuracy_matched=_ratio(np.trace(mat[:2, :2]), tp))
    for k, name in enumerate(CLASSES):
        tp_c, pred_c, gt_c = mat[k, k], mat[:, k].sum(), mat[k, :].sum()
        out[f"{name}_n_gt"] = gt_c
        out[f"{name}_n_pred"] = pred_c
        out[f"{name}_precision"] = _ratio(tp_c, pred_c)
        out[f"{name}_recall"] = _ratio(tp_c, gt_c)
        out[f"{name}_f1"] = _ratio(2 * tp_c, pred_c + gt_c)
    return {k: (float(v) if v is not None else None) for k, v in out.items()}

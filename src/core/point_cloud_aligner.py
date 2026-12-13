# -*- coding: utf-8 -*-
"""Shared pieces of the per-tile channel alignment (Stage 2.5).

The alignment itself is src/core/nucleus_align.py. This module keeps what it, the tile
position solver (Stage 2.9) and the alignment QC share:
  - _effective_z_extent, _voxelize_to_grid: occupancy grids for the alignment QC
  - soma-TF containment score and shift search: alignment QC and Stage 2.9
  - applying shifts to CSVs, saving offsets, checks on settings and coordinate frames

The old single-shift alignment (chain / direct / sequential_joint) was removed on
2026-12-13; see the git history. resolve_align_settings still returns its settings
because Stage 2.9 hashes that function and saved _align_settings.json files hold them.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Isotropic z-extent for single-z-slice cells
# ──────────────────────────────────────────────────────────────────────────────

def _effective_z_extent(cell, xy_res_um, z_res_um):
    """
    For cells spanning only one z-slice, infer z extent from XY diameter
    assuming an isotropic (spherical) shape.

    Returns (z_lo_f, z_hi_f) as float slice indices.
    Multi-slice cells are returned unchanged.
    """
    z_min = float(cell.get('z_min', 0))
    z_max = float(cell.get('z_max', 0))
    if z_max > z_min:
        return z_min, z_max

    xy_diam_px = max(
        cell.get('x2_3d', 0) - cell.get('x1_3d', 0),
        cell.get('y2_3d', 0) - cell.get('y1_3d', 0),
        1.0,
    )
    z_span = max(1.0, xy_diam_px * xy_res_um / z_res_um)
    z_ctr  = z_min
    return z_ctr - z_span / 2.0, z_ctr + z_span / 2.0


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Voxelize cells into a 3D binary occupancy grid
# ──────────────────────────────────────────────────────────────────────────────

def _voxelize_to_grid(cells, z_lo, z_hi, x_min, x_max, y_min, y_max,
                      bin_size, xy_res_um=0.65, z_res_um=8.0):
    """
    Rasterize cell 3D boxes into a binary occupancy grid of shape (Nx, Ny, Nz).

    Grid axes: x (column) → axis 0, y (row) → axis 1, z (slice) → axis 2.
    XY bin size = bin_size px.  Z bin size = 1 slice.

    Uses per_z_boxes for per-slice accuracy; falls back to the aggregate 3D box.
    Single-z-slice cells get their z extent expanded isotropically via
    _effective_z_extent() before rasterization.
    """
    nz = max(1, int(round(z_hi - z_lo)))
    nx = max(1, int(np.ceil((x_max - x_min) / bin_size)))
    ny = max(1, int(np.ceil((y_max - y_min) / bin_size)))
    grid = np.zeros((nx, ny, nz), dtype=np.uint8)

    for cell in cells:
        cell_z_lo, cell_z_hi = _effective_z_extent(cell, xy_res_um, z_res_um)
        z_start = max(int(z_lo), int(np.floor(cell_z_lo)))
        z_end   = min(int(z_hi) - 1, int(np.ceil(cell_z_hi)))

        per_z = cell.get('per_z_boxes', {})

        # Fall-back aggregate XY box
        agg_x1 = cell.get('x1_3d', cell.get('cx', 0))
        agg_y1 = cell.get('y1_3d', cell.get('cy', 0))
        agg_x2 = cell.get('x2_3d', cell.get('cx', 0))
        agg_y2 = cell.get('y2_3d', cell.get('cy', 0))

        for z_slice in range(z_start, z_end + 1):
            z_bin = z_slice - int(z_lo)
            if z_bin < 0 or z_bin >= nz:
                continue

            if z_slice in per_z:
                b = per_z[z_slice]
                bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
            else:
                bx1, by1, bx2, by2 = agg_x1, agg_y1, agg_x2, agg_y2

            xi1 = max(0, int((bx1 - x_min) / bin_size))
            xi2 = min(nx - 1, int(np.ceil((bx2 - x_min) / bin_size)))
            yi1 = max(0, int((by1 - y_min) / bin_size))
            yi2 = min(ny - 1, int(np.ceil((by2 - y_min) / bin_size)))

            if xi2 >= xi1 and yi2 >= yi1:
                grid[xi1:xi2 + 1, yi1:yi2 + 1, z_bin] = 1

    return grid


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Soma-TF containment score at a given pixel/slice shift
# ──────────────────────────────────────────────────────────────────────────────

def _cell_arrays(cells):
    """Vectorize a list of vol_list cell dicts into centroid + bbox numpy arrays."""
    centroids = np.array([[c.get('cx', 0), c.get('cy', 0), c.get('cz', 0)] for c in cells],
                         dtype=float)
    x1 = np.array([c.get('x1_3d', 0) for c in cells], dtype=float)
    y1 = np.array([c.get('y1_3d', 0) for c in cells], dtype=float)
    x2 = np.array([c.get('x2_3d', 0) for c in cells], dtype=float)
    y2 = np.array([c.get('y2_3d', 0) for c in cells], dtype=float)
    z1 = np.array([c.get('z_min', 0) for c in cells], dtype=float)
    z2 = np.array([c.get('z_max', 0) for c in cells], dtype=float)
    return centroids, x1, y1, x2, y2, z1, z2


def _prepare_soma_containment_index(soma_cells):
    """
    Precompute the soma centroid/bbox arrays, bounding-sphere radii and
    cKDTree used by _containment_score(). Call once per
    find_shift_containment() invocation and reuse across all candidate shifts.
    """
    centroids, x1, y1, x2, y2, z1, z2 = _cell_arrays(soma_cells)
    radii = np.maximum(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) / 2, 1.0)
    max_radius = float(radii.max())
    tree = cKDTree(centroids)
    return dict(centroids=centroids, x1=x1, y1=y1, x2=x2, y2=y2, z1=z1, z2=z2,
                radii=radii, max_radius=max_radius, tree=tree)


def _containment_score(soma_idx, tf_arrays, dx, dy, dz,
                       max_center_dist_ratio, xy_margin, z_pad):
    """
    Score how well TF cells satisfy strict 3D bbox containment inside a soma
    cell after shifting TF coordinates by (dx, dy, dz). Vectorized batch
    query (cKDTree.query_ball_point with workers=1) + NumPy masking,
    mirroring stitcher.match_soma_3d_iou's approach.

    Mirrors stitcher.annotate_soma_with_tf_containment(): XY/Z bbox
    containment (with xy_margin / z_pad tolerance) AND centroid distance
    <= max_center_dist_ratio * soma_radius.

    Returns (count, margin_sum):
      count      : number of TF cells matched to some soma (primary score).
      margin_sum : sum, over matched TF cells, of the *closest* match's
                   (gate_radius - dist) margin. Many nearby shifts can tie
                   on count when TF nuclei sit well inside the gate radius,
                   so margin_sum breaks ties toward the shift that centers
                   nuclei most tightly on their matched soma, rather than
                   an arbitrary edge of the tied plateau.

    soma_idx  : dict from _prepare_soma_containment_index(), precomputed once.
    tf_arrays : tuple from _cell_arrays(tf_cells), precomputed once.
    """
    tf_centroids, t_x1, t_y1, t_x2, t_y2, t_z1, t_z2 = tf_arrays
    n_tf = len(tf_centroids)
    if n_tf == 0:
        return 0, 0.0

    shift = np.array([dx, dy, dz], dtype=float)
    tf_pts = tf_centroids + shift

    candidate_lists = soma_idx['tree'].query_ball_point(
        tf_pts, r=soma_idx['max_radius'] * 2, workers=1
    )
    counts = np.array([len(c) for c in candidate_lists], dtype=np.int64)
    if counts.sum() == 0:
        return 0, 0.0

    i_arr = np.repeat(np.arange(n_tf, dtype=np.int64), counts)
    j_arr = np.concatenate([np.asarray(c, dtype=np.int64) for c in candidate_lists if len(c) > 0])

    tf_x1c, tf_x2c = t_x1[i_arr] + dx, t_x2[i_arr] + dx
    tf_y1c, tf_y2c = t_y1[i_arr] + dy, t_y2[i_arr] + dy
    tf_z1c, tf_z2c = t_z1[i_arr] + dz, t_z2[i_arr] + dz

    s_x1, s_y1, s_x2, s_y2 = soma_idx['x1'][j_arr], soma_idx['y1'][j_arr], soma_idx['x2'][j_arr], soma_idx['y2'][j_arr]
    s_z1, s_z2 = soma_idx['z1'][j_arr], soma_idx['z2'][j_arr]

    contained_xy = ((s_x1 - xy_margin <= tf_x1c) & (tf_x2c <= s_x2 + xy_margin) &
                    (s_y1 - xy_margin <= tf_y1c) & (tf_y2c <= s_y2 + xy_margin))
    # z_pad slices of tolerance on exactly one side only, never both at once
    # (padding both sides simultaneously lets a truncated box balloon into an
    # oversized capture window) — applies the same way to single- and multi-layer
    # soma boxes.
    contained_z = ((tf_z1c >= s_z1 - z_pad) & (tf_z2c <= s_z2)) | ((tf_z1c >= s_z1) & (tf_z2c <= s_z2 + z_pad))
    ok = contained_xy & contained_z
    if not ok.any():
        return 0, 0.0

    dists = np.linalg.norm(soma_idx['centroids'][j_arr] - tf_pts[i_arr], axis=1)
    gate_radius = max_center_dist_ratio * soma_idx['radii'][j_arr]
    gate_ok = dists <= gate_radius
    matched = ok & gate_ok
    if not matched.any():
        return 0, 0.0

    m_i = i_arr[matched]
    m_margin = gate_radius[matched] - dists[matched]

    order = np.argsort(m_i)
    m_i_sorted, m_margin_sorted = m_i[order], m_margin[order]
    unique_i, start_idx = np.unique(m_i_sorted, return_index=True)
    best_margin_per_tf = np.maximum.reduceat(m_margin_sorted, start_idx)

    return int(unique_i.size), float(best_margin_per_tf.sum())


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Coarse containment search: displacement histogram
# ──────────────────────────────────────────────────────────────────────────────

def _displacement_peaks(soma_idx, tf_arrays, xy_range_px, z_range_slices,
                        max_center_dist_ratio, n_peaks=3, bin_px=2):
    """
    Coarse soma<->TF shift candidates from the histogram of (soma centroid - TF centroid).

    A TF nucleus contributes to the containment count at shift s only when some
    soma centroid lies within the gate radius of (TF centroid + s), i.e. when
    s ~= soma - TF. Histogramming those displacements over the search window and
    smoothing with the gate radius therefore approximates the containment count
    for every candidate shift at once, from a single KD-tree query. The 3D FFT
    of occupancy grids used by find_shift() does not: large soma boxes and dense
    small nuclei give correlation peaks unrelated to containment, and the fine
    search that follows only looks +/-fine_xy_px around whatever FFT returned.

    Returns up to n_peaks (dx, dy, dz) candidates, strongest first, separated by
    at least the smoothing radius.
    """
    from scipy.ndimage import uniform_filter

    soma_c = soma_idx['centroids']
    tf_c = tf_arrays[0]
    if len(soma_c) == 0 or len(tf_c) == 0:
        return [(0, 0, 0)]
    r_xy, r_z = float(xy_range_px), max(int(z_range_slices), 0)
    scale = np.array([1.0, 1.0, r_xy / max(r_z, 0.5)])
    groups = cKDTree(soma_c * scale).query_ball_point(tf_c * scale, r=r_xy, p=np.inf, workers=1)
    counts = np.fromiter((len(g) for g in groups), dtype=np.int64, count=len(groups))
    if counts.sum() == 0:
        return [(0, 0, 0)]
    ti = np.repeat(np.arange(len(tf_c)), counts)
    si = np.fromiter((j for g in groups for j in g), dtype=np.int64, count=int(counts.sum()))
    d = soma_c[si] - tf_c[ti]

    n_xy = int(np.ceil(r_xy / bin_px))
    edges_xy = (np.arange(-n_xy, n_xy + 2) - 0.5) * bin_px
    edges_z = np.arange(-r_z, r_z + 2) - 0.5
    hist, _ = np.histogramdd(d, bins=(edges_xy, edges_xy, edges_z))
    gate = max_center_dist_ratio * float(np.median(soma_idx['radii']))
    k_xy = 2 * int(np.ceil(gate / bin_px)) + 1
    hist = uniform_filter(hist, size=(k_xy, k_xy, 3), mode='constant')

    centers_xy = (edges_xy[:-1] + edges_xy[1:]) / 2
    centers_z = (edges_z[:-1] + edges_z[1:]) / 2
    sup_xy = max(k_xy, int(np.ceil(4 / bin_px)))
    peaks = []
    work = hist.copy()
    for _ in range(n_peaks):
        if work.max() <= 0:
            break
        i, j, k = np.unravel_index(np.argmax(work), work.shape)
        peaks.append((int(round(centers_xy[i])), int(round(centers_xy[j])), int(round(centers_z[k]))))
        work[max(i - sup_xy, 0):i + sup_xy + 1, max(j - sup_xy, 0):j + sup_xy + 1,
             max(k - 1, 0):k + 2] = 0
    return peaks or [(0, 0, 0)]


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Coarse + fine containment search
# ──────────────────────────────────────────────────────────────────────────────


def _coarse_from_peaks(soma_idx, tf_arrays, xy_range_px, z_range_slices,
                       max_center_dist_ratio, xy_margin=0, z_pad=0):
    """每个候选峰先在 ±2 px / ±1 层内做小范围包含打分，取最好的作为精搜索中心。"""
    best_c, best_c_score = (0, 0, 0), (-1, -1.0)
    for cx, cy, cz in _displacement_peaks(soma_idx, tf_arrays, xy_range_px, z_range_slices,
                                          max_center_dist_ratio):
        for ddx in range(-2, 3):
            for ddy in range(-2, 3):
                for ddz in range(-1, 2):
                    sc = _containment_score(soma_idx, tf_arrays, cx + ddx, cy + ddy, cz + ddz,
                                            max_center_dist_ratio, xy_margin, z_pad)
                    if sc > best_c_score:
                        best_c_score, best_c = sc, (cx + ddx, cy + ddy, cz + ddz)
    return best_c


def _fine_containment(soma_idx, tf_arrays, center, fine_xy_px, fine_z_slices,
                      max_center_dist_ratio, xy_margin=0, z_pad=0):
    """
    Fine search in pixel/slice space around the coarse peak, scored by containment.

    (count, margin_sum) compared lexicographically: count is the primary
    objective, margin_sum breaks ties toward the best-centered shift when
    several nearby candidates all achieve the same containment count.

    The candidate (soma, TF) pairs are gathered from the KD-tree **once**, with the
    radius grown to cover the whole fine window, instead of re-querying for every
    candidate shift as _containment_score() does. That is exact, not an approximation:
    bbox containment already implies the two centroids are within the soma's
    half-diagonal (<= max_radius), so the radius filter never removes a pair that
    could match — a wider radius only adds pairs that fail the tests anyway.
    Gathering the pairs is what dominates the cost (one Python list per TF cell), so
    hoisting it out of the loop is what makes a pooled whole-brain estimate feasible.

    Returns (dx, dy, dz, count).
    """
    tf_centroids, t_x1, t_y1, t_x2, t_y2, t_z1, t_z2 = tf_arrays
    n_tf = len(tf_centroids)
    dx0, dy0, dz0 = (int(v) for v in center)
    if n_tf == 0 or len(soma_idx['centroids']) == 0:
        return dx0, dy0, dz0, 0

    span = float(np.sqrt(2.0) * fine_xy_px + fine_z_slices)
    radius = soma_idx['max_radius'] * 2 + span
    base = tf_centroids + np.array([dx0, dy0, dz0], dtype=float)
    lists = soma_idx['tree'].query_ball_point(base, r=radius, workers=1)
    counts = np.fromiter((len(c) for c in lists), dtype=np.int64, count=n_tf)
    total = int(counts.sum())
    if total == 0:
        return dx0, dy0, dz0, 0

    i_arr = np.repeat(np.arange(n_tf, dtype=np.int64), counts)
    j_arr = np.fromiter((j for c in lists for j in c), dtype=np.int64, count=total)
    del lists

    # 与 shift 无关的量，先取好
    tx1, tx2 = t_x1[i_arr], t_x2[i_arr]
    ty1, ty2 = t_y1[i_arr], t_y2[i_arr]
    tz1, tz2 = t_z1[i_arr], t_z2[i_arr]
    tc = tf_centroids[i_arr]
    sx1, sx2 = soma_idx['x1'][j_arr], soma_idx['x2'][j_arr]
    sy1, sy2 = soma_idx['y1'][j_arr], soma_idx['y2'][j_arr]
    sz1, sz2 = soma_idx['z1'][j_arr], soma_idx['z2'][j_arr]
    sc = soma_idx['centroids'][j_arr]
    gate_radius = max_center_dist_ratio * soma_idx['radii'][j_arr]

    best_score = (-1, -1.0)
    best_dx, best_dy, best_dz = dx0, dy0, dz0
    for ddx in range(-fine_xy_px, fine_xy_px + 1):
        for ddy in range(-fine_xy_px, fine_xy_px + 1):
            for ddz in range(-fine_z_slices, fine_z_slices + 1):
                dx_c, dy_c, dz_c = dx0 + ddx, dy0 + ddy, dz0 + ddz
                ok = ((sx1 - xy_margin <= tx1 + dx_c) & (tx2 + dx_c <= sx2 + xy_margin) &
                      (sy1 - xy_margin <= ty1 + dy_c) & (ty2 + dy_c <= sy2 + xy_margin))
                z1c, z2c = tz1 + dz_c, tz2 + dz_c
                ok &= (((z1c >= sz1 - z_pad) & (z2c <= sz2)) |
                       ((z1c >= sz1) & (z2c <= sz2 + z_pad)))
                if not ok.any():
                    continue
                d = sc[ok] - (tc[ok] + np.array([dx_c, dy_c, dz_c], dtype=float))
                dist = np.sqrt((d * d).sum(axis=1))
                gate = gate_radius[ok]
                matched = dist <= gate
                if not matched.any():
                    continue
                m_i = i_arr[ok][matched]
                m_margin = gate[matched] - dist[matched]
                order = np.argsort(m_i)
                m_i_sorted, m_margin_sorted = m_i[order], m_margin[order]
                _uniq, start_idx = np.unique(m_i_sorted, return_index=True)
                score = (int(_uniq.size),
                         float(np.maximum.reduceat(m_margin_sorted, start_idx).sum()))
                if score > best_score:
                    best_score = score
                    best_dx, best_dy, best_dz = dx_c, dy_c, dz_c

    return int(best_dx), int(best_dy), int(best_dz), max(best_score[0], 0)


def containment_shift_from_arrays(soma_idx, tf_arrays, xy_range_px, z_range_slices,
                                  fine_xy_px, fine_z_slices, max_center_dist_ratio,
                                  xy_margin=0, z_pad=0, coarse_tf_arrays=None):
    """
    find_shift_containment 的数组版入口（粗搜索固定用位移直方图）。

    soma_idx / tf_arrays 由 _prepare_soma_containment_index / _cell_arrays 生成，
    不必来自同一个 tile —— solve_tile_positions.py 用它把全脑所有 tile 的细胞汇总起来，
    一次只估 3 个常数，而不是每个 tile 各估一次。

    coarse_tf_arrays : 粗搜索阶段改用的（通常更小的）TF 数组。粗搜索只要把中心定到
                       ±2 px 以内，用抽样点云就够，而它的候选数比精搜索还多。

    Returns (dx, dy, dz, matched_fraction)。
    """
    n_tf = len(tf_arrays[0])
    if n_tf == 0 or len(soma_idx['centroids']) == 0:
        return 0, 0, 0, 0.0
    center = _coarse_from_peaks(soma_idx, coarse_tf_arrays if coarse_tf_arrays is not None
                                else tf_arrays, xy_range_px, z_range_slices,
                                max_center_dist_ratio, xy_margin, z_pad)
    dx, dy, dz, count = _fine_containment(soma_idx, tf_arrays, center, fine_xy_px, fine_z_slices,
                                          max_center_dist_ratio, xy_margin, z_pad)
    return dx, dy, dz, float(count) / max(1, n_tf)


# ──────────────────────────────────────────────────────────────────────────────
# 6.  Apply shift to a per-tile detection CSV
# ──────────────────────────────────────────────────────────────────────────────

def apply_shift_to_csv(in_csv_path, dx, dy, dz, out_csv_path, slice_names=None,
                       tile_name=None, channel_id=None):
    """
    Add (dx, dy) to bbox columns and dz to z column of a detection CSV.

    CSV columns expected: slice_name, x1, y1, x2, y2, class, score, mean, z
    Sign convention: aligned_coord = raw_coord + shift  (same as visualizer).

    slice_names : optional list of the tile's slice names (no extension) in z
                  order, so z (1-based) <-> slice_names[z - 1]. When given and
                  dz != 0, slice_name is rewritten to match the shifted z. Rows
                  shifted outside [1, len(slice_names)] get an empty slice_name
                  (Stage 3 drops them anyway: they fall outside the stitched z range).
    """
    if not os.path.exists(in_csv_path):
        return

    from src.core.provenance import provenance_columns
    df = provenance_columns(pd.read_csv(in_csv_path),
                            tile_name or os.path.basename(in_csv_path),
                            channel_id or "")
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    if df.empty:
        _atomic_to_csv(df, out_csv_path)
        return

    for col in ['x1', 'x2']:
        if col in df.columns:
            df[col] = df[col].astype(float) + dx
    for col in ['y1', 'y2']:
        if col in df.columns:
            df[col] = df[col].astype(float) + dy
    if 'z' in df.columns:
        df['z'] = df['z'].astype(int) + int(dz)
        if dz != 0 and slice_names is not None and 'slice_name' in df.columns:
            n = len(slice_names)
            df['slice_name'] = [slice_names[z - 1] if 1 <= z <= n else '' for z in df['z']]

    _atomic_to_csv(df, out_csv_path)


def _atomic_to_csv(df, path):
    """先写 .part 再改名：进程中途被杀不会留下半截 CSV 被当成已完成。"""
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8', newline='', buffering=8 * 1024 * 1024) as handle:
        df.to_csv(handle, index=False)
    os.replace(tmp, path)


# ──────────────────────────────────────────────────────────────────────────────
# 7.  Save per-tile offset JSON for traceability
# ──────────────────────────────────────────────────────────────────────────────

def save_tile_offsets(tile_name, shifts, scores, out_dir):
    """Write per-tile offset summary to JSON."""
    payload = {
        ch_id: {
            "dx": int(v[0]), "dy": int(v[1]), "dz": int(v[2]),
            "iou_score": round(scores.get(ch_id, 0.0), 4),
        }
        for ch_id, v in shifts.items()
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{tile_name}_offsets.json")
    with open(out_path + '.part', 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    os.replace(out_path + '.part', out_path)
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 8.  Channels that get an aligned CSV
# ──────────────────────────────────────────────────────────────────────────────

def _aligned_channel_ids(routing):
    """每个 tile 要写对齐 CSV 的通道 id（含 double_exposure 的第二曝光）。"""
    ids = []
    for ch in routing:
        ids.append(ch['id'])
        if ch.get('double_exposure'):
            ids.append(ch['second_intensity_id'])
    return ids


# ──────────────────────────────────────────────────────────────────────────────
# 9.  Frame checks and alignment settings
# ──────────────────────────────────────────────────────────────────────────────


def validate_stitching_xml_frame(xml_path, frame_channel):
    """Check named solver XMLs against the configured stitching frame."""
    name = os.path.basename(xml_path or '')
    prefix, suffix = 'xml_merging_', '.xml'
    if name.startswith(prefix) and name.endswith(suffix):
        named_frame = name[len(prefix):-len(suffix)]
        if named_frame != frame_channel:
            raise ValueError(
                f"XML frame {named_frame!r} does not match "
                f"stitching_reference_channel={frame_channel!r}: {xml_path}")


def validate_alignment_frame(align_dir, tile_names, channel_ids, frame_channel):
    """Reject incomplete or differently framed alignment checkpoints."""
    for tile in tile_names:
        path = os.path.join(align_dir, f"{tile}_offsets.json")
        if not os.path.isfile(path):
            raise ValueError(f"Missing alignment offsets for tile {tile}: {path}")
        with open(path, encoding='utf-8') as f:
            offsets = json.load(f)
        for cid in channel_ids:
            if cid not in offsets or any(k not in offsets[cid] for k in ('dx', 'dy', 'dz')):
                raise ValueError(f"Alignment offsets for tile {tile} lack {cid}")
        frame = offsets[frame_channel]
        if any(int(frame[k]) != 0 for k in ('dx', 'dy', 'dz')):
            raise ValueError(f"Alignment for tile {tile} is not in {frame_channel} frame: {frame}")


def validate_cached_geometry(previous, current, results_dir, settings):
    """Reject reused alignment/global checkpoints after coordinate config changes."""
    align_dir = os.path.join(results_dir, '3_2d_aligned')
    has_alignment = os.path.isdir(align_dir) and any(
        name.endswith('_offsets.json') for name in os.listdir(align_dir))
    downstream = ('5_2d_global', '6_3d_global', '7_colocalization')
    has_global = any(
        os.path.isdir(os.path.join(results_dir, stage)) and
        any(name.endswith(('.csv', '.pkl')) for name in os.listdir(os.path.join(results_dir, stage)))
        for stage in downstream)
    if not (has_alignment or has_global):
        return
    if previous is None:
        logging.warning("Legacy alignment: checking saved stage settings and coordinate frames.")
        return

    old_routing = [ch for ch in previous.get('channels_routing', [])
                   if ch.get('active', True)]
    old_somas = [ch['id'] for ch in old_routing if ch.get('type', 'soma') == 'soma']
    old_ref = previous.get('pre_align_params', {}).get('reference_channel')
    old_ref = old_ref or (old_somas[0] if old_somas else None)
    old_xml = previous.get('paths', {}).get('pATHXML') or ''
    new_xml = current.get('paths', {}).get('pATHXML') or ''
    # The directory rename changes only the stored XML path, not its geometry.
    old_xml = old_xml.replace('5_analysis_report/tile_positions/',
                              '5_2d_global/tile_positions/').replace(
                                  '5_analysis_report\\tile_positions\\',
                                  '5_2d_global\\tile_positions\\')
    name = os.path.basename(old_xml)
    named_frame = name[len('xml_merging_'):-len('.xml')] if (
        name.startswith('xml_merging_') and name.endswith('.xml')) else None
    old_frame = previous.get('stitching_reference_channel') or named_frame or old_ref
    new_ref = settings['reference_channel']
    new_frame = settings['stitching_reference_channel']

    if has_alignment and old_ref != new_ref:
        raise ValueError(
            f"Alignment reference changed {old_ref!r} -> {new_ref!r}; "
            "archive/regenerate 3_2d_aligned and downstream checkpoints")
    frame_dir_key = next(
        (ch.get('dir_key') for ch in current.get('channels_routing', [])
         if ch.get('active', True) and ch['id'] == new_frame), None)
    old_solver_xml = os.path.join(
        results_dir, '5_2d_global', 'tile_positions',
        f'xml_merging_{new_frame}.xml')
    new_channel_xml = (os.path.join(current['paths'][frame_dir_key], 'xml_merging.xml')
                       if frame_dir_key and current.get('paths', {}).get(frame_dir_key) else '')
    def same_path(left, right):
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))
    relocated_xml = (frame_dir_key and same_path(old_xml, old_solver_xml)
                     and same_path(new_xml, new_channel_xml))
    if has_global and (old_ref != new_ref or old_frame != new_frame or
                       (not same_path(old_xml, new_xml) and not relocated_xml)):
        raise ValueError(
            "Stitching geometry/reference changed while global checkpoints exist; "
            "archive/regenerate 5_2d_global, 6_3d_global, 7_colocalization, "
            "and downstream reports")

ALIGN_SETTINGS_FILE = "_align_settings.json"


def resolve_align_settings(config, routing_config):
    """
    Resolve every setting that influences the Stage 2.5 shifts, defaults applied,
    so one dict both drives the alignment and is persisted next to its outputs.

    Raises ValueError for an invalid reference_channel / tf_align_mode.
    """
    pa = config.get('pre_align_params', {})
    dp = config.get('detection_params', {})
    zl = pa.get('z_linker', config.get('z_linker', {}))
    sample_count = pa.get('sample_z_count', pa.get('sample_z_center_count', 50))
    sample_start = pa.get('sample_z_start_slice')
    sample_fraction = pa.get('sample_z_start_fraction')
    if ('sample_z_count' in pa and 'sample_z_center_count' in pa
            and pa['sample_z_count'] != pa['sample_z_center_count']):
        raise ValueError('sample_z_count and legacy sample_z_center_count disagree')
    if sample_start is not None:
        if isinstance(sample_start, bool) or not isinstance(sample_start, int) or sample_start < 1:
            raise ValueError('sample_z_start_slice must be a positive integer (1-based)')
        if sample_fraction is not None:
            raise ValueError('Specify sample_z_start_slice OR sample_z_start_fraction, not both')
    if sample_fraction is not None:
        if (isinstance(sample_fraction, bool)
                or not isinstance(sample_fraction, (int, float))
                or not np.isfinite(sample_fraction) or not 0 <= sample_fraction < 1):
            raise ValueError('sample_z_start_fraction must be finite and in [0, 1)')
    if sample_start is not None or sample_fraction is not None or 'sample_z_count' in pa:
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
            raise ValueError('sample_z_count must be a positive integer')
    soma_ids = [ch['id'] for ch in routing_config if ch.get('type', 'soma') == 'soma']
    tf_ids   = [ch['id'] for ch in routing_config if ch.get('type') == 'tf']

    ref = pa.get('reference_channel') or (soma_ids[0] if soma_ids else None)
    if soma_ids and ref not in soma_ids:
        raise ValueError(f"❌ pre_align_params.reference_channel='{ref}' 不是已激活的 soma 通道 {soma_ids}")
    frame = config.get('stitching_reference_channel') or ref
    active_ids = {ch['id'] for ch in routing_config}
    if frame not in active_ids:
        raise ValueError(f"stitching_reference_channel={frame!r} is not an active channel {sorted(active_ids)}")
    mode = pa.get('tf_align_mode', 'chain')
    if mode not in ('chain', 'direct', 'sequential_joint'):
        raise ValueError(
            f"pre_align_params.tf_align_mode={mode!r} must be chain, direct, or sequential_joint")
    if mode == 'sequential_joint' and (
            sorted(soma_ids) != ['GFP', 'RFP'] or sorted(tf_ids) != ['Olig2', 'Sox9']):
        raise ValueError(
            "sequential_joint requires GFP/RFP soma and Sox9/Olig2 TF; "
            "reference_channel must be an active soma channel")

    if mode == 'sequential_joint':
        jp = {
            'joint_local_xy': int(pa.get('joint_local_xy', 2)),
            'joint_local_z': int(pa.get('joint_local_z', 1)),
            'joint_max_scored_cells': int(pa.get('joint_max_scored_cells', 1500)),
            'joint_sox_radius': float(pa.get('joint_sox_radius', 10.0)),
            'joint_sox_z_scale': float(pa.get('joint_sox_z_scale', 6.0)),
        }
        if (jp['joint_local_xy'] < 0 or jp['joint_local_z'] < 0
                or jp['joint_max_scored_cells'] < 1
                or jp['joint_sox_radius'] <= 0
                or jp['joint_sox_z_scale'] <= 0):
            raise ValueError('Invalid sequential_joint search or Sox9 distance parameters')
    else:
        jp = None

    def _z_link(p):
        return {'iou_thresh': p.get('iou_thresh', 0.35), 'min_z_layers': p.get('min_z_layers', 1),
                'max_cell_z_span': p.get('max_cell_z_span', 5), 'max_z_gap': p.get('max_z_gap', 0)}

    zl_tf = zl.get('tf', {})
    return {
        'reference_channel': ref,
        'stitching_reference_channel': frame,
        'tf_align_mode': mode,
        # compute_tile_channel_shifts treats soma_ch_ids[0] as the reference (stable sort)
        'soma_ch_ids': sorted(soma_ids, key=lambda c: c != ref),
        'tf_ch_ids': tf_ids,
        'z_link': {'soma': _z_link(zl.get('soma', {})), 'tf': _z_link(zl_tf)},
        'sample_z_center_count': sample_count,
        **({'sample_z_count': sample_count} if 'sample_z_count' in pa else {}),
        **({'sample_z_start_slice': sample_start} if sample_start is not None else {}),
        **({'sample_z_start_fraction': sample_fraction} if sample_fraction is not None else {}),
        'voxel_bin_size_px': pa.get('voxel_bin_size_px', 4),
        'xy_search_range_px': pa.get('xy_search_range_px', 30),
        'z_search_range_slices': pa.get('z_search_range_slices', 5),
        'xy_fine_search_px': pa.get('xy_fine_search_px', 8),
        'z_fine_search_slices': pa.get('z_fine_search_slices', 2),
        'xy_resolution_um': dp.get('xy_resolution_um', 0.65),
        'z_resolution_um': dp.get('z_resolution_um', 8.0),
        'max_center_dist_ratio': zl_tf.get('max_center_dist_ratio', 0.3),
        'containment_z_pad': zl_tf.get('containment_z_pad', 0),
        'containment_coarse': pa.get('containment_coarse', 'displacement_hist'),
        **({'joint_params': jp} if jp is not None else {}),
        **({'measured_offsets_source': os.path.abspath(
            pa['measured_offsets_source'])}
           if pa.get('measured_offsets_source') else {}),
    }


def check_align_settings(align_dir, settings):
    """
    Refuse to reuse alignment outputs produced with different settings.

    apply_shift_to_csv outputs are never overwritten, so re-running Stage 2.5 with
    changed settings would silently mix old and new shifts.
    Returns True when saved settings match, False when there is nothing to compare
    (fresh directory, or legacy outputs from before settings were saved — logged).
    Raises ValueError on a mismatch.
    """
    path = os.path.join(align_dir, ALIGN_SETTINGS_FILE)
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            saved = json.load(f)
        # 这个键出现之前的对齐结果都是用 FFT 粗搜索算的
        saved.setdefault('containment_coarse', 'fft')
        saved.setdefault('stitching_reference_channel', saved.get('reference_channel'))
        current = json.loads(json.dumps(settings))
        if saved != current:
            changed = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
            details = "; ".join(f"{k}: {saved.get(k)!r} -> {current.get(k)!r}" for k in changed)
            raise ValueError(
                f"❌ 对齐设置与 {align_dir} 里已有的结果不一致（{details}）。"
                f"已有的对齐 CSV 不会被覆盖，请删除该目录后重跑 Stage 2.5。"
                + ('（只想沿用旧结果的话，在 pre_align_params 里设 "containment_coarse": "fft"。）'
                   if changed == ['containment_coarse'] else "")
            )
        return True
    if os.path.isdir(align_dir) and any(f.endswith(('_result.csv', '_offsets.json'))
                                        for f in os.listdir(align_dir)):
        if settings['tf_align_mode'] == 'sequential_joint':
            raise ValueError(
                f"Existing alignment outputs in {align_dir} have no _align_settings.json; "
                "use a fresh result directory for sequential_joint")
        logging.warning(f"⚠️ {align_dir} 已有对齐结果但没有 {ALIGN_SETTINGS_FILE}（旧版本生成），"
                        f"无法校验参数是否一致；如果改过对齐参数，请删除该目录后重跑。")
    return False


def save_align_settings(align_dir, settings):
    """Write the resolved settings next to the alignment outputs."""
    os.makedirs(align_dir, exist_ok=True)
    with open(os.path.join(align_dir, ALIGN_SETTINGS_FILE), 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)

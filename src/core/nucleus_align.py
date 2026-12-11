"""Stage 2.5 'nucleus first' channel alignment (pre_align_params.nucleus_first).

Order per tile, every step measured on the whole tile depth, band by band:
  1. TF <-> TF: every other nucleus channel onto the anchor nucleus channel (the
     stitching frame if it is a TF channel). Nuclei are dense, so each depth band
     gives a sharp displacement peak.
  2. nuclei -> soma: the reference soma channel onto the union of the aligned nuclei.
  3. soma -> soma: every other soma channel onto the aligned reference soma channel.

A shift is (dx(z), dy(z), dz): xy may change with depth (piecewise linear through
the band estimates), which corrects a tile that is tilted between channels; dz is
one integer per channel. Shifts are in the stitching frame (frame channel = 0).

Why a separate module: point_cloud_aligner.resolve_align_settings is hashed by
Stage 2.9 (tile_position_pipeline.SOLVE_CODE) and the whole of
point_cloud_aligner.py by the existing alignment checkpoints. Configs that do not
set nucleus_first never reach this code.

Outputs per tile, as in point_cloud_aligner.align_tile:
  <tile>_<ch>_result.csv     aligned detections (per-row xy shift)
  <tile>_offsets.json        dx/dy/dz = the shift at the tile's median object depth
                             (readers that expect one shift per tile get the best
                             single value) + z_profile [[z, dx, dy], ...] + dz
  <tile>_measured_offsets.json, diagnostics/<tile>.json, <tile>_alignment_manifest.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

VERSION = 1

DEFAULTS = {
    'band_slices': 60,          # depth band for TF <-> TF
    'band_step': 30,
    'soma_band_slices': 120,    # somas are sparser: wider bands
    'soma_band_step': 60,
    'search_px': 40,            # displacement search radius (raw px)
    'dz_range': 6,              # dz candidates -dz_range..dz_range (layers)
    'min_pairs_tf': 1000,       # candidate pairs a band needs (TF <-> TF)
    'min_pairs_soma': 150,      # (soma steps)
    'min_peak_ratio': 3.0,      # peak / mean background of the displacement histogram
    'max_objects': 20000,       # moving objects sampled per band
    'refine_px': 3,             # pairs within this of the peak give the sub-pixel shift
    'max_knot_jump_px': 4.0,    # knots further than this from their running median are dropped
}


def resolve_nucleus_first(config, settings):
    """Add settings['nucleus_first'] when pre_align_params.nucleus_first is set.

    true -> defaults; a dict overrides single keys. Unknown keys raise."""
    raw = config.get('pre_align_params', {}).get('nucleus_first')
    if not raw:
        return settings
    params = dict(DEFAULTS)
    if isinstance(raw, dict):
        unknown = set(raw) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'pre_align_params.nucleus_first: unknown keys {sorted(unknown)}')
        params.update(raw)
    if not settings['tf_ch_ids'] or not settings['soma_ch_ids']:
        raise ValueError('nucleus_first needs at least one soma and one TF channel')
    params['version'] = VERSION
    settings['nucleus_first'] = params
    return settings


# ---------------------------------------------------------------------------
# Objects and displacement peaks
# ---------------------------------------------------------------------------

def _objects(vol_list):
    """vol_list from run_z_linker -> float array [cx, cy, z_min, z_max]."""
    if not vol_list:
        return np.zeros((0, 4))
    return np.array([[(v['x1_3d'] + v['x2_3d']) / 2, (v['y1_3d'] + v['y2_3d']) / 2,
                      v['z_min'], v['z_max']] for v in vol_list], dtype=float)


def _displacements(ref, mov, dz, search_px, max_objects, rng, z_tol=1.0):
    """ref - mov xy displacement for every pair within search_px whose z midpoints
    are within z_tol layers once mov is moved by dz.

    Midpoints, not range overlap: a soma spans several layers, so with overlap
    every dz within its span matches about equally and no dz stands out. A nucleus
    sits near the middle of its soma's depth, so midpoints work for that pair too
    (with a wider tolerance)."""
    if len(ref) == 0 or len(mov) == 0:
        return np.zeros((0, 2))
    if len(mov) > max_objects:
        mov = mov[rng.choice(len(mov), max_objects, replace=False)]
    mov_mid = (mov[:, 2] + mov[:, 3]) / 2 + dz
    ref_mid = (ref[:, 2] + ref[:, 3]) / 2
    keep = (ref_mid >= mov_mid.min() - z_tol) & (ref_mid <= mov_mid.max() + z_tol)
    ref, ref_mid = ref[keep], ref_mid[keep]
    if len(ref) == 0:
        return np.zeros((0, 2))
    hits = cKDTree(ref[:, :2]).query_ball_point(mov[:, :2], search_px)
    n = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
    if n.sum() == 0:
        return np.zeros((0, 2))
    i = np.repeat(np.arange(len(mov)), n)
    j = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if h])
    ok = np.abs(ref_mid[j] - mov_mid[i]) <= z_tol
    return ref[j[ok], :2] - mov[i[ok], :2]


def _peak(d, search_px, refine_px):
    """-> (dx, dy, n_near_peak, peak_ratio, signal) of a displacement cloud.

    signal = pairs near the peak minus the pairs a flat background would put in
    the same disc; it compares dz candidates fairly (a larger z overlap raises
    every bin, not only the peak)."""
    if len(d) == 0:
        return 0.0, 0.0, 0, 0.0, 0.0
    edges = np.arange(-search_px, search_px + 1.0, 1.0)
    hist = gaussian_filter(np.histogram2d(d[:, 0], d[:, 1], bins=[edges, edges])[0], 1.0)
    ix, iy = np.unravel_index(hist.argmax(), hist.shape)
    centre = (edges[:-1] + edges[1:]) / 2
    px, py = centre[ix], centre[iy]
    near = np.hypot(d[:, 0] - px, d[:, 1] - py) <= refine_px
    background = hist.mean()
    ratio = float(hist.max() / background) if background > 0 else 0.0
    inside = np.abs(d).max(axis=1) <= search_px
    expected = inside.sum() * np.pi * refine_px ** 2 / (2 * search_px) ** 2
    signal = float(near.sum() - expected)
    if near.sum() == 0:
        return float(px), float(py), 0, ratio, signal
    return (float(np.median(d[near, 0])), float(np.median(d[near, 1])), int(near.sum()), ratio, signal)


def _best_dz(ref, mov, p, rng, z_tol, dz_center):
    """Integer dz in dz_center +- dz_range whose displacement peak stands highest
    above the background."""
    found = []
    for dz in range(dz_center - p['dz_range'], dz_center + p['dz_range'] + 1):
        found.append((dz, _peak(_displacements(ref, mov, dz, p['search_px'], p['max_objects'], rng, z_tol),
                                p['search_px'], p['refine_px'])))
    # A z tolerance of a layer lets neighbouring dz values match the same pairs, so
    # the signal has a plateau, not a spike: take the signal-weighted centre of
    # everything within 80% of the maximum.
    signal = np.array([pk[4] for _, pk in found])
    if signal.max() <= 0:
        # Nothing stands above the background (a tile with hardly any tissue): keep
        # dz_center; the bands then fail their thresholds and the step is not measured.
        return dz_center, dict(found)[dz_center], {int(z): round(pk[4], 1) for z, pk in found}
    top = signal >= 0.8 * signal.max()
    dz = int(round(float(np.average([z for z, _ in found], weights=np.where(top, signal, 0.0)))))
    peak = dict(found)[dz]
    return dz, peak, {int(z): round(pk[4], 1) for z, pk in found}


def estimate_profile(ref, mov, p, band, step, min_pairs, rng, z_tol=1.0, dz_center=0):
    """Shift that puts `mov` onto `ref`: (knots [[z, dx, dy], ...], dz, report).

    z of a knot is the moving channel's own (raw) depth. Bands with too few pairs
    or a flat histogram are skipped and filled by interpolation. Empty knots =
    nothing could be measured (caller keeps the shift at zero)."""
    report = {'n_ref': int(len(ref)), 'n_mov': int(len(mov)), 'bands': []}
    if len(ref) == 0 or len(mov) == 0:
        report['status'] = 'missing_objects'
        return [], 0, report
    dz, whole, signal_by_dz = _best_dz(ref, mov, p, rng, z_tol, dz_center)
    report['dz'] = int(dz)
    report['z_tol'] = z_tol
    report['signal_by_dz'] = signal_by_dz
    report['dz_at_search_edge'] = abs(dz - dz_center) == p['dz_range']
    report['whole_tile'] = {'dx': whole[0], 'dy': whole[1], 'n': whole[2], 'peak_ratio': whole[3],
                            'signal': whole[4]}
    mid = (mov[:, 2] + mov[:, 3]) / 2
    knots = []
    start = np.floor(mid.min())
    while start <= mid.max():
        sel = (mid >= start) & (mid < start + band)
        if sel.sum() > 0:
            dx, dy, n, ratio, _ = _peak(_displacements(ref, mov[sel], dz, p['search_px'],
                                                       p['max_objects'], rng, z_tol),
                                     p['search_px'], p['refine_px'])
            ok = n >= min_pairs and ratio >= p['min_peak_ratio']
            z = float(np.median(mid[sel]))
            report['bands'].append({'z': z, 'n_objects': int(sel.sum()), 'dx': dx, 'dy': dy,
                                    'n': n, 'peak_ratio': ratio, 'used': bool(ok)})
            if ok:
                knots.append([z, dx, dy])
        start += step
    knots = _clean_knots(knots, p['max_knot_jump_px'], report)
    if not knots:
        ok = whole[2] >= min_pairs and whole[3] >= p['min_peak_ratio']
        if ok:
            knots = [[float(np.median(mid)), whole[0], whole[1]]]
            report['status'] = 'whole_tile_only'
        else:
            report['status'] = 'not_measured'
            return [], 0, report
    else:
        report['status'] = 'profile'
    return knots, int(dz), report


def _clean_knots(knots, max_jump, report):
    """Drop knots far from the running median of their neighbours (bad bands),
    then smooth what is left with that running median."""
    if len(knots) < 3:
        return knots
    k = np.array(knots)
    med = np.column_stack([k[:, 0]] + [
        np.array([np.median(k[max(i - 1, 0):i + 2, c]) for i in range(len(k))]) for c in (1, 2)])
    keep = np.hypot(k[:, 1] - med[:, 1], k[:, 2] - med[:, 2]) <= max_jump
    report['knots_dropped'] = int((~keep).sum())
    return med[keep].tolist()


def evaluate(knots, z):
    """(dx, dy) of a profile at depths z; constant beyond the end knots."""
    z = np.asarray(z, dtype=float)
    if not knots:
        return np.zeros_like(z), np.zeros_like(z)
    k = np.asarray(knots, dtype=float)
    return np.interp(z, k[:, 0], k[:, 1]), np.interp(z, k[:, 0], k[:, 2])


def _moved(obj, knots, dz):
    out = obj.copy()
    sx, sy = evaluate(knots, (obj[:, 2] + obj[:, 3]) / 2)
    out[:, 0] += sx
    out[:, 1] += sy
    out[:, 2:] += dz
    return out


def tile_profiles(per_ch_vol_lists, settings, seed=0):
    """-> ({channel: (knots, dz)} in the stitching frame, report)."""
    p = settings['nucleus_first']
    rng = np.random.default_rng(seed)
    obj = {cid: _objects(v) for cid, v in per_ch_vol_lists.items()}
    frame = settings['stitching_reference_channel']
    tfs = list(settings['tf_ch_ids'])
    somas = list(settings['soma_ch_ids'])            # reference soma first
    anchor = frame if frame in tfs else tfs[0]
    profiles = {anchor: ([], 0)}
    report = {'anchor_nucleus_channel': anchor, 'steps': {}}

    unmeasured = set()
    for cid in tfs:
        if cid == anchor:
            continue
        knots, dz, rep = estimate_profile(obj[anchor], obj[cid], p, p['band_slices'], p['band_step'],
                                          p['min_pairs_tf'], rng)
        profiles[cid] = (knots, dz)
        report['steps'][f'{cid}->{anchor}'] = rep
        if not knots:
            unmeasured.add(cid)

    nuclei = np.vstack([_moved(obj[c], *profiles[c]) for c in tfs if len(obj[c])] or [np.zeros((0, 4))])
    ref_soma = somas[0]
    knots, dz, rep = estimate_profile(nuclei, obj[ref_soma], p, p['soma_band_slices'],
                                      p['soma_band_step'], p['min_pairs_soma'], rng, z_tol=1.5)
    profiles[ref_soma] = (knots, dz)
    report['steps'][f'{ref_soma}->nuclei'] = rep
    if not knots:
        # The other soma channels are measured against this one, so they go with it.
        unmeasured.update(somas)
    ref_aligned = _moved(obj[ref_soma], knots, dz)

    for cid in somas[1:]:
        k2, dz2, rep = estimate_profile(ref_aligned, obj[cid], p, p['soma_band_slices'],
                                        p['soma_band_step'], p['min_pairs_soma'], rng, dz_center=dz)
        # k2 already maps cid onto the *aligned* reference soma, i.e. into the frame.
        profiles[cid] = (k2, dz2)
        report['steps'][f'{cid}->{ref_soma}'] = rep
        if not k2:
            unmeasured.add(cid)
    report['unmeasured'] = sorted(unmeasured)

    # If the anchor nucleus channel is not the frame (frame is a soma channel),
    # re-express every shift relative to the frame channel.
    if frame not in profiles:
        raise ValueError(f'stitching frame {frame!r} is not an aligned channel')
    if profiles[frame][0] or profiles[frame][1]:
        fk, fdz = profiles[frame]
        base = {}
        for cid, (k, dz) in profiles.items():
            zs = [kk[0] for kk in k] + [kk[0] for kk in fk]
            ax, ay = evaluate(k, zs)
            bx, by = evaluate(fk, np.asarray(zs) + dz - fdz)
            base[cid] = ([[z, a - c, b - d] for z, a, b, c, d in zip(zs, ax, ay, bx, by)], dz - fdz)
        base[frame] = ([], 0)
        profiles = base
    return profiles, report


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def apply_profile_to_csv(in_csv, knots, dz, out_csv, slice_names, tile_name, channel_id):
    """Per-row version of point_cloud_aligner.apply_shift_to_csv."""
    if not os.path.exists(in_csv):
        return
    from src.core.point_cloud_aligner import _atomic_to_csv
    from src.core.provenance import provenance_columns
    df = provenance_columns(pd.read_csv(in_csv), tile_name, channel_id)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    if not df.empty:
        sx, sy = evaluate(knots, df['z'].astype(float).to_numpy())
        for col in ('x1', 'x2'):
            df[col] = df[col].astype(float) + sx
        for col in ('y1', 'y2'):
            df[col] = df[col].astype(float) + sy
        df['z'] = df['z'].astype(int) + int(dz)
        if dz and 'slice_name' in df.columns:
            n = len(slice_names)
            df['slice_name'] = [slice_names[z - 1] if 1 <= z <= n else '' for z in df['z']]
    _atomic_to_csv(df, out_csv)


def _input_signature(tile_name, det_dir, routing, settings):
    from src.core.point_cloud_aligner import _aligned_channel_ids
    from src.core.provenance import file_sha256, file_stamp
    return {
        'inputs': {
            cid: file_stamp(path, with_hash=True) if os.path.isfile(path) else None
            for cid in _aligned_channel_ids(routing)
            for path in [os.path.join(det_dir, f"{tile_name}_{cid}_result.csv")]
        },
        'nucleus_align_sha256': file_sha256(__file__),
        'nucleus_first': settings['nucleus_first'],
    }


def tile_done(tile_name, det_dir, align_dir, routing, settings):
    """Completion check for one tile (offsets JSON + manifest are written last)."""
    from src.core.provenance import content_signature, manifest_outputs_valid, manifest_output_path
    offsets_file = os.path.join(align_dir, f"{tile_name}_offsets.json")
    manifest_path = os.path.join(align_dir, f"{tile_name}_alignment_manifest.json")
    if not (os.path.isfile(offsets_file) and os.path.isfile(manifest_path)):
        return False
    with open(manifest_path, encoding='utf-8') as handle:
        saved = json.load(handle)
    if any(not manifest_output_path(manifest_path, name).is_file() for name in saved.get('outputs', {})):
        return False
    if (content_signature(saved['input_signature'])
            != content_signature(_input_signature(tile_name, det_dir, routing, settings))
            or not manifest_outputs_valid(manifest_path, saved)):
        raise ValueError(f'Existing alignment checkpoint conflicts with inputs or outputs: {manifest_path}. '
                         'Archive the affected alignment before recomputing.')
    return True


def align_tile(tile_path, det_dir, align_dir, routing, settings, sample_window_override=None):
    """Stage 2.5 for one tile in nucleus_first mode. Returns missing detection CSVs."""
    from src.core.point_cloud_aligner import _aligned_channel_ids, save_tile_offsets
    from src.core.provenance import write_output_manifest
    from src.core.z_linker import run_z_linker

    tile_name = os.path.basename(tile_path)
    slice_names = [os.path.splitext(f)[0] for f in sorted(
        f for f in os.listdir(tile_path)
        if f.lower().endswith(('.tif', '.tiff')) and not f.startswith('.'))]
    no_tissue = bool(sample_window_override) and sample_window_override.get('start') is None

    per_ch, missing = {}, []
    for ch in routing:
        cid, ctype = ch['id'], ch.get('type', 'soma')
        path = os.path.join(det_dir, f"{tile_name}_{cid}_result.csv")
        per_ch[cid] = []
        if not os.path.isfile(path):
            missing.append(path)
            continue
        if no_tissue:
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        mat = df[["x1", "y1", "x2", "y2", "score", "mean", "class", "z"]].values
        mat[:, 6] = np.array([f"{v}_{cid}" for v in mat[:, 6]])
        _, per_ch[cid] = run_z_linker(mat, **settings['z_link']['soma' if ctype == 'soma' else 'tf'])

    if no_tissue:
        profiles = {ch['id']: ([], 0) for ch in routing}
        # Nothing to measure; marked unmeasured so these zeros stay out of the sample
        # median (fill_unmeasured), which harmlessly fills them too (they hold no cells).
        report = {'status': 'no_tissue',
                  'unmeasured': [c for c in profiles if c != settings['stitching_reference_channel']]}
    else:
        profiles, report = tile_profiles(per_ch, settings)
    unmeasured = set(report['unmeasured'])
    for ch in routing:
        if ch.get('double_exposure'):
            profiles[ch['second_intensity_id']] = profiles[ch['id']]
            if ch['id'] in unmeasured:
                unmeasured.add(ch['second_intensity_id'])

    # One representative shift per channel, at the tile's median object depth.
    depths = [((v['z_min'] + v['z_max']) / 2) for vols in per_ch.values() for v in vols]
    z_rep = float(np.median(depths)) if depths else 0.0
    shifts, scores = {}, {}
    for cid, (knots, dz) in profiles.items():
        sx, sy = evaluate(knots, [z_rep])
        shifts[cid] = (int(round(float(sx[0]))), int(round(float(sy[0]))), int(dz))
        scores[cid] = 1.0 if knots or cid == settings['stitching_reference_channel'] else 0.0

    os.makedirs(align_dir, exist_ok=True)
    for cid in _aligned_channel_ids(routing):
        knots, dz = profiles.get(cid, ([], 0))
        apply_profile_to_csv(os.path.join(det_dir, f"{tile_name}_{cid}_result.csv"), knots, dz,
                             os.path.join(align_dir, f"{tile_name}_{cid}_result.csv"),
                             slice_names, tile_name, cid)

    ref = settings['reference_channel']
    window = {'mode': 'nucleus_first', 'no_tissue': no_tissue, 'total_slices': len(slice_names),
              'z_start': 1, 'z_stop_exclusive': len(slice_names) + 1, 'count': len(slice_names)}
    measured = {
        'reference_channel': ref, 'tf_align_mode': settings['tf_align_mode'], 'z_center': z_rep,
        'shifts': {cid: dict(zip(('dx', 'dy', 'dz'),
                                 (v[0] - shifts[ref][0], v[1] - shifts[ref][1], v[2] - shifts[ref][2])))
                   for cid, v in shifts.items()},
        'scores': scores, 'sample_window': window,
        'z_profiles': {cid: {'knots': k, 'dz': dz} for cid, (k, dz) in profiles.items()},
    }
    measured_path = os.path.join(align_dir, f'{tile_name}_measured_offsets.json')
    diag_dir = os.path.join(align_dir, 'diagnostics')
    os.makedirs(diag_dir, exist_ok=True)
    diag_path = os.path.join(diag_dir, f'{tile_name}.json')
    for path, payload in ((measured_path, measured),
                          (diag_path, dict(report, tile=tile_name, z_representative=z_rep,
                                           slice_names=slice_names))):
        with open(path + '.part', 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
        os.replace(path + '.part', path)

    offsets_path = save_tile_offsets(tile_name, shifts, scores, align_dir)
    with open(offsets_path, encoding='utf-8') as handle:
        offsets = json.load(handle)
    for cid, (knots, dz) in profiles.items():
        offsets[cid]['z_profile'] = [[round(z, 2), round(x, 3), round(y, 3)] for z, x, y in knots]
        offsets[cid]['measured'] = cid not in unmeasured
    with open(offsets_path + '.part', 'w', encoding='utf-8') as handle:
        json.dump(offsets, handle, indent=2)
    os.replace(offsets_path + '.part', offsets_path)

    outputs = [offsets_path, measured_path, diag_path] + [
        os.path.join(align_dir, f"{tile_name}_{cid}_result.csv")
        for cid in _aligned_channel_ids(routing)
        if os.path.isfile(os.path.join(det_dir, f"{tile_name}_{cid}_result.csv"))]
    write_output_manifest(os.path.join(align_dir, f"{tile_name}_alignment_manifest.json"),
                          outputs, _input_signature(tile_name, det_dir, routing, settings))
    return missing


def fill_unmeasured(tile_names, det_dir, align_dir, routing, settings):
    """Give channels a tile could not measure the sample's median shift.

    Runs after every tile is aligned. A tile with hardly any tissue (sample edge) has
    too few objects for a displacement peak; leaving its shift at zero would put its
    cells several layers off. Its channels get the median representative shift
    (dx, dy, dz) of the tiles where they were measured, applied as a constant.
    Idempotent: filled channels are marked and skipped on a re-run. Returns
    {tile: [channels filled]}."""
    from src.core.point_cloud_aligner import _aligned_channel_ids
    from src.core.provenance import manifest_output_path, write_output_manifest

    def load(tile):
        with open(os.path.join(align_dir, f'{tile}_offsets.json'), encoding='utf-8') as handle:
            return json.load(handle)

    offsets = {tile: load(tile) for tile in tile_names}
    frame = settings['stitching_reference_channel']
    channels = _aligned_channel_ids(routing)
    medians = {}
    for cid in channels:
        vals = [(o[cid]['dx'], o[cid]['dy'], o[cid]['dz']) for o in offsets.values()
                if cid in o and o[cid].get('measured', True) and not o[cid].get('filled_from_sample_median')]
        if vals:
            medians[cid] = tuple(int(round(float(np.median(v)))) for v in zip(*vals))
    filled = {}
    for tile, off in offsets.items():
        todo = [cid for cid in channels if cid in off and cid != frame
                and not off[cid].get('measured', True) and not off[cid].get('filled_from_sample_median')
                and cid in medians]
        if not todo:
            continue
        manifest_path = os.path.join(align_dir, f"{tile}_alignment_manifest.json")
        with open(manifest_path, encoding='utf-8') as handle:
            saved = json.load(handle)
        slice_names = _slice_names_from_measured(align_dir, tile)
        for cid in todo:
            dx, dy, dz = medians[cid]
            apply_profile_to_csv(os.path.join(det_dir, f"{tile}_{cid}_result.csv"),
                                 [[0.0, float(dx), float(dy)]], dz,
                                 os.path.join(align_dir, f"{tile}_{cid}_result.csv"),
                                 slice_names, tile, cid)
            off[cid].update({'dx': dx, 'dy': dy, 'dz': dz, 'z_profile': [],
                             'filled_from_sample_median': True})
        path = os.path.join(align_dir, f'{tile}_offsets.json')
        with open(path + '.part', 'w', encoding='utf-8') as handle:
            json.dump(off, handle, indent=2)
        os.replace(path + '.part', path)
        measured_path = os.path.join(align_dir, f'{tile}_measured_offsets.json')
        with open(measured_path, encoding='utf-8') as handle:
            measured = json.load(handle)
        measured['filled_from_sample_median'] = {cid: list(medians[cid]) for cid in todo}
        with open(measured_path + '.part', 'w', encoding='utf-8') as handle:
            json.dump(measured, handle, indent=2)
        os.replace(measured_path + '.part', measured_path)
        write_output_manifest(manifest_path,
                              [str(manifest_output_path(manifest_path, name)) for name in saved['outputs']],
                              saved['input_signature'])
        filled[tile] = todo
    return filled


def _slice_names_from_measured(align_dir, tile):
    """Slice names in z order, as align_tile used them (stored in the diagnostics)."""
    with open(os.path.join(align_dir, 'diagnostics', f'{tile}.json'), encoding='utf-8') as handle:
        return json.load(handle)['slice_names']

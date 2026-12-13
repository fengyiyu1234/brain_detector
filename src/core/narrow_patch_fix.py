"""Remove detections of the redundant narrow YOLO patches from finished samples (CPU only).

    python -m src.core.narrow_patch_fix --config CONFIG            # check only, writes nothing
    python -m src.core.narrow_patch_fix --config CONFIG --apply    # rebuild the raw YOLO CSVs

Before 2026-12-13 the worker ran an extra window on every tile's right and bottom edge
(128 px wide on 2048 px tiles; see patch_grid.py). Its boxes are in
1_2d_raw/*_candidates.csv together with the origin of their patch, so no GPU is needed:

  1. Drop the candidates whose patch is not in the corrected grid.
  2. Redo the per-slice NMS on the rest. A regular box that a narrow-patch box had
     suppressed comes back; its `mean` is measured on the raw image.
  3. Rewrite *_result.csv, *_candidates.csv and *_inputs.json of the YOLO channels.

Boxes that stay keep their detection_id and row. Checks, per tile and channel, which stop
the run: the NMS on the unchanged candidates must give the saved boxes back, and on every
image that is read the recomputed `mean` of the saved boxes must equal the saved value.

--apply builds everything in narrow_patch_fix_staging/ first (a restarted run continues
there). Only then the old YOLO files, 3_2d_aligned ... 7_colocalization and qc move to
old_results_before_narrow_patch_fix/; nothing is deleted. StarDist files and the filtered
TF CSVs stay. Afterwards rerun the pipeline with --require-detection-done.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config.loader import expand_double_exposure_channels, load_config  # noqa: E402
from src.core.patch_grid import patch_origins  # noqa: E402
from src.core.provenance import atomic_json, file_sha256, stable_id  # noqa: E402
from src.core.stitcher import stitchDetection  # noqa: E402

ARCHIVE = 'old_results_before_narrow_patch_fix'
STAGING = 'narrow_patch_fix_staging'
READY = '_ready.json'
DOWNSTREAM = ('3_2d_aligned', '3_2d_aligned_fusion', '4_2d_filtered', '5_2d_global',
              '6_3d_global', '7_colocalization', 'qc')
SUFFIXES = ('result.csv', 'candidates.csv', 'inputs.json')
BOX = ['x1', 'y1', 'x2', 'y2']


def grid(dp):
    """(size, step, allowed x origins, allowed y origins) of the corrected window grid."""
    size, step = int(dp['tILESIZE']), int(dp['step'])
    return (size, step, set(patch_origins(size, int(dp['xsize']), step)),
            set(patch_origins(size, int(dp['ysize']), step)))


def read_text(path):
    # Text columns: rows that stay are written back unchanged.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def nms(cand):
    """Worker NMS per slice and class (cand needs a 0..n-1 index).

    Returns the kept rows in result-file order, and for each suppressed row its winner and IoU."""
    boxes = cand[BOX + ['score']].astype(float).to_numpy()
    # Equal scores: prefer the box the worker kept, since argsort orders ties differently on
    # each CPU. The step is far below float32 spacing, so other scores keep their order.
    saved = (cand['decision'] == 'kept').to_numpy()
    boxes[saved, 4] = np.nextafter(boxes[saved, 4], np.inf)
    winner, iou, order = {}, {}, []
    for _, group in cand.groupby(['z', 'class'], sort=False):   # file order, like the worker
        positions = group.index.to_numpy()
        _, picked, suppressed = stitchDetection(boxes[positions], return_trace=True)
        order += [int(positions[i]) for i in picked]
        for local, (by, value) in suppressed.items():
            winner[int(positions[local])] = int(positions[by])
            iou[int(positions[local])] = value
    return order, winner, iou


def edge_ratio(boxes, size, dp):
    """Box density in the strips the narrow windows covered, relative to the rest of the tile."""
    extra_x = [x for x in range(0, size, int(dp['step'])) if x not in grid(dp)[2]]
    extra_y = [y for y in range(0, size, int(dp['step'])) if y not in grid(dp)[3]]
    x0, y0 = min(extra_x, default=size), min(extra_y, default=size)
    xy = boxes.astype(float).to_numpy()
    cx, cy = (xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2
    edge = int(((cx >= x0) | (cy >= y0)).sum())
    return edge, len(xy) - edge, size * size - x0 * y0, x0 * y0


def find_image(channel_dir, recorded):
    """Recorded source_image in the channel's current folder (data may have been moved)."""
    parts = recorded.replace('\\', '/').split('/')
    for n in (3, 2):
        path = Path(channel_dir, *parts[-n:])
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f'{recorded} not found below {channel_dir}')


def measure_means(rows, channel_dir, size, saved):
    """`mean` of each box in rows (same rectangle as the worker); checks the saved ones."""
    import cv2
    means = {}
    saved_by_image = dict(tuple(saved.groupby('source_image')))
    for source, group in rows.groupby('source_image', sort=False):
        image = cv2.imread(find_image(channel_dir, source), cv2.IMREAD_ANYDEPTH)
        if image is None:
            raise OSError(f'Unreadable image: {source}')
        if image.ndim == 3:
            image = image[:, :, 0]
        if image.shape != (size, size):
            raise ValueError(f'{source}: image {image.shape}, expected tILESIZE {size}')

        def mean(row):
            x1, y1, x2, y2 = (int(round(float(row[c]))) for c in BOX)
            part = image[max(0, y1):min(size, y2), max(0, x1):min(size, x2)]
            return float(part.mean()) if part.size else 0.0

        for _, row in saved_by_image.get(source, saved.iloc[:0]).iterrows():
            if not np.isclose(mean(row), float(row['mean']), rtol=1e-6, atol=1e-6):
                raise ValueError(f'{source}: saved mean {row["mean"]} of {row["detection_id"]} '
                                 f'is not reproduced ({mean(row)}); is this the right image?')
        for index, row in group.iterrows():
            means[index] = mean(row)
    return means


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def fix_tile(raw_dir, staging, tile, channel, channel_dir, dp):
    """Check one tile and channel; with a staging folder also write its corrected files."""
    size, _, xs, ys = grid(dp)
    stem = f'{tile}_{channel}_'
    raw = Path(raw_dir)
    result_path, cand_path, inputs_path = (raw / (stem + s) for s in SUFFIXES)
    result, cand = read_text(result_path), read_text(cand_path)
    old = result.set_index('detection_id', drop=False)
    order, _, _ = nms(cand)
    # Row order is not compared; it may differ between boxes with equal scores.
    if sorted(cand['detection_id'].iloc[order]) != sorted(result['detection_id']):
        raise ValueError(f'{result_path}: NMS on the saved candidates does not give the saved boxes')

    regular = (cand['patch_x'].astype(float).isin(xs) & cand['patch_y'].astype(float).isin(ys))
    new = cand[regular].reset_index(drop=True)
    order, winner, iou = nms(new)
    ids = new['detection_id'].tolist()
    added = [i for i in order if not ids[i]]
    kept = set(order)
    info = {'tile': tile, 'channel': channel, 'boxes_before': len(result), 'boxes_after': len(order),
            'narrow_candidates': int((~regular).sum()), 'boxes_restored': len(added),
            'images_to_read': new['source_image'].iloc[added].nunique()}
    for key, boxes in (('before', result[BOX]), ('after', new[BOX].iloc[order])):
        (info[f'edge_{key}'], info[f'inner_{key}'],
         info['edge_px'], info['inner_px']) = edge_ratio(boxes, size, dp)
    if staging is None or not info['narrow_candidates']:
        return info

    out = [Path(staging) / (stem + s) for s in SUFFIXES]
    source = {'result_sha256': file_sha256(result_path), 'candidates_sha256': file_sha256(cand_path)}
    if out[2].is_file():   # written last: this tile was finished by an interrupted run
        done = json.loads(out[2].read_text(encoding='utf-8'))['narrow_patch_fix']
        if all(done[k] == v for k, v in source.items()):
            return info
    means = measure_means(new.iloc[added], channel_dir, size, result) if added else {}
    for i in added:
        ids[i] = stable_id('raw2d', 'narrow_patch_fix', new['candidate_id'].iloc[i])
    rows = []
    for i in order:
        if ids[i] in old.index:
            rows.append(old.loc[ids[i]].tolist())
            continue
        c = new.iloc[i]
        values = {**{k: c[k] for k in ('slice_name', *BOX, 'class', 'score', 'z', 'source_image')},
                  'mean': means[i], 'detection_id': ids[i], 'raw_slice_name': c['slice_name'],
                  'raw_z': c['z'], 'score_type': 'yolo_confidence',
                  'intensity_region': 'raw_rectangle',
                  'parent_detection_ids': json.dumps([ids[i]], separators=(',', ':'))}
        rows.append([values[k] for k in result.columns])
    new['detection_id'] = [ids[i] if i in kept else '' for i in range(len(new))]
    new['suppressed_by_detection_id'] = [ids[winner[i]] if i in winner else '' for i in range(len(new))]
    new['decision'] = ['kept' if i in kept else 'suppressed_nms' for i in range(len(new))]
    new['suppression_iou'] = [iou.get(i, '') for i in range(len(new))]
    write_csv(out[0], result.columns, rows)
    write_csv(out[1], new.columns, new.itertuples(index=False, name=None))
    inputs = json.loads(inputs_path.read_text(encoding='utf-8'))
    inputs.update(rows_written=len(rows), output_size=out[0].stat().st_size,
                  output_sha256=file_sha256(out[0]), candidate_output_size=out[1].stat().st_size,
                  candidate_output_sha256=file_sha256(out[1]),
                  narrow_patch_fix={**source, **{k: info[k] for k in (
                      'boxes_before', 'boxes_after', 'narrow_candidates', 'boxes_restored')}})
    atomic_json(out[2], inputs)
    return info


def swap(result_dir):
    """Archive the old files and move the staged ones in. Safe to repeat after an interruption."""
    staging, archive = result_dir / STAGING, result_dir / ARCHIVE
    (archive / '1_2d_raw').mkdir(parents=True, exist_ok=True)
    for name in DOWNSTREAM:
        if (result_dir / name).is_dir():
            if (archive / name).exists():
                raise FileExistsError(f'{archive / name} already exists; new results were written?')
            shutil.move(str(result_dir / name), str(archive / name))
    if (result_dir / 'runtime_config.json').is_file() and not (archive / 'runtime_config.json').exists():
        shutil.copy2(result_dir / 'runtime_config.json', archive)
    for name in json.loads((staging / READY).read_text(encoding='utf-8'))['files']:
        target, saved = result_dir / '1_2d_raw' / name, archive / '1_2d_raw' / name
        if not (staging / name).exists():
            continue   # moved in by the interrupted run
        if not saved.exists():
            os.replace(target, saved)
        os.replace(staging / name, target)
    os.replace(staging / READY, archive / 'narrow_patch_fix.json')
    staging.rmdir()


def summarize(table):
    rows = []
    for channel, g in table.groupby('channel'):
        row = {'channel': channel, 'tiles': len(g)}
        row.update({k: int(g[k].sum()) for k in (
            'boxes_before', 'boxes_after', 'narrow_candidates', 'boxes_restored', 'images_to_read')})
        for key in ('before', 'after'):
            inner = g[f'inner_{key}'].sum() / g['inner_px'].sum()
            edge = g[f'edge_{key}'].sum() / max(g['edge_px'].sum(), 1)
            row[f'edge/inner_{key}'] = round(edge / inner, 2) if inner else float('nan')
        rows.append(row)
    return pd.DataFrame(rows)


def map_path(path, rules):
    for rule in rules:
        old, new = rule.split('=', 1)
        if path.startswith(old):
            return new + path[len(old):]
    return path


def run(args):
    cfg = load_config(args.config)
    paths = {k: map_path(v, args.path_map) if isinstance(v, str) else v for k, v in cfg['paths'].items()}
    result_dir, dp = Path(paths['pATHRESULT']), cfg['detection_params']
    raw_dir = result_dir / '1_2d_raw'
    if not raw_dir.is_dir():
        raise SystemExit(f'{raw_dir} does not exist; if the data was moved, update the config '
                         'or pass --path-map OLD=NEW')
    if args.apply and args.tiles:
        raise SystemExit('--apply works on whole samples; use --tiles only for checks')
    staging = result_dir / STAGING
    if args.apply and (staging / READY).is_file():
        print('Corrected files are complete; finishing the interrupted file swap.')
        swap(result_dir)
        return
    if args.apply and (cfg.get('tile_position_params') or {}).get('enabled'):
        raise SystemExit('tile_position_params.enabled is true: the rerun would solve new tile '
                         'positions, and cells would leave the frame of the registered stitched image. '
                         'Set pATHXML to the XML of the finished run and disable it first '
                         '(scripts/tsc/prepare_nucleus_first.py does this).')
    channels = [ch for ch in expand_double_exposure_channels(
        [c for c in cfg['channels_routing'] if c.get('active', True)]) if ch['model'] == 'yolo']
    jobs = []
    for ch in channels:
        suffix = f"_{ch['id']}_result.csv"
        tiles = sorted(p.name[:-len(suffix)] for p in raw_dir.glob('*' + suffix))
        jobs += [(t, ch['id'], paths[ch['dir_key']]) for t in tiles if not args.tiles or t in args.tiles]
    if not jobs:
        raise SystemExit(f'No YOLO result CSV in {raw_dir}')
    if args.apply:
        staging.mkdir(exist_ok=True)
    infos = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fix_tile, str(raw_dir), str(staging) if args.apply else None,
                               t, c, d, dp) for t, c, d in jobs]
        try:
            for i, future in enumerate(as_completed(futures), 1):
                infos.append(future.result())
                if i % 10 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)} tile-channels', flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    table = pd.DataFrame(infos).sort_values(['channel', 'tile'])
    print(summarize(table).to_string(index=False))
    changed = table[table['narrow_candidates'] > 0]
    if not args.apply:
        print('Check only: nothing was written.')
    elif changed.empty:
        staging.rmdir()
        print('No narrow-patch candidates: nothing to do.')
    else:
        files = [f'{r.tile}_{r.channel}_{s}' for r in changed.itertuples() for s in SUFFIXES]
        atomic_json(staging / READY, {'config': str(args.config), 'files': files,
                                      'tiles': json.loads(table.to_json(orient='records'))})
        swap(result_dir)
        print(f'Done. Old files: {result_dir / ARCHIVE}\nNext: run_inference.py --config '
              f'{args.config} --require-detection-done')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--apply', action='store_true', help='write the corrected files (default: check only)')
    ap.add_argument('--tiles', nargs='+', help='check only these tiles')
    ap.add_argument('--path-map', nargs='+', default=[], metavar='OLD=NEW',
                    help='replace path prefixes of the config, e.g. on Windows or after moving data')
    ap.add_argument('--workers', type=int,
                    default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    run(ap.parse_args())


if __name__ == '__main__':
    main()

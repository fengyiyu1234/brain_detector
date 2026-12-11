# -*- coding: utf-8 -*-
#python scripts/run_inference.py --config config/config.json
import argparse
import csv
import json
import os
from pathlib import Path
import sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import time
import logging
import pickle
import multiprocessing as mp
import numpy as np
import torch
from tqdm import tqdm
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from src.config.loader import load_config, expand_double_exposure_channels, expand_result_date
from src.core.result_layout import migrate_result_layout, result_paths
from src.core.pipeline_steps import resolve_stop_step, stop_after
from src.core.resume import (channel_sources, downstream_directory, resume_config, raw_detection_settings)
from src.utils.logger import setup_logging
from src.utils.io import (listTile, listTile_from_local_csvs, loadTeraxml,
                          save_run_metadata, compute_grid_fallback_offsets)
from src.utils.markers import channel_marker, class_markers, split_class
import multiprocessing.connection
from src.core.worker import run_tile_process
from src.core.detection_filter import (
    FILTER_SCHEMA_VERSION, atomic_write_csv, filter_detection_df, resolve_filter_params, source_dir_for_channel,
)
from src.core.local_contrast import (
    CONTRAST_SUBDIR, contrast_paths, contrast_ready, contrast_settings, run_contrast_tile,
)
from src.core.snr_filter import apply_snr_filter, resolve_snr_filter, snr_filter_signature
from src.core.stitcher import fuse_dual_intensity_2d
from src.core.patch_fragments import (
    candidate_paths as fragment_candidate_paths, resolve_patch_fragment,
    signature as fragment_signature, suppress_patch_fragments)
from src.core.channel_stage3 import stitch_and_link_channel
from src.core.coloc_sources import (cell_id, coloc_display_box, colocalization_status,
                                    primary_source_trace, source_3d_json,
                                    write_match_evidence, write_source_3d,
                                    write_source_boxes)
from src.core.provenance import (provenance_columns, file_sha256, file_stamp,
                                 model_fingerprints, comparable_model_fingerprints,
                                 atomic_json,
                                 output_manifest_valid, write_output_manifest,
                                 source_sha256)
from src.core import stitcher
from src.core.tile_position_pipeline import run_tile_position_stage, solver_code_sha256, tile_position_frame
from src.core.seam_offsets import resolve_params as resolve_seam_params, run_seam_offset_stage
from src.core.stitcher import (match_soma_3d_iou, merge_soma_volumes_union, soma_match_metrics,
                               annotate_soma_with_tf_containment,
                               _merge_class, suppress_cross_class_overlap,
                               suppress_cross_class_per_channel,
                               tf_nucleus_groups, tf_nucleus_z_ranges, unify_nucleus_matches)
from src.core.z_linker import stage3_link_params
from src.core.align_window import WINDOW_FILE, resolve_window_mode, tile_windows
from src.core import nucleus_align
from src.core.point_cloud_aligner import (
    align_tile, tile_alignment_done,
    resolve_align_settings, check_align_settings, save_align_settings,
    validate_alignment_frame, validate_stitching_xml_frame,
    validate_cached_geometry, validate_measurement_source,
)
from concurrent.futures import ProcessPoolExecutor, as_completed


def align_worker_count(pre_align_cfg, n_tasks):
    """Stage 2.5 worker count; defaults to the allocated CPUs or local CPU count."""
    allocated = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
    n = pre_align_cfg.get('n_workers') or allocated
    return max(1, min(int(n), n_tasks, allocated))


_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


class _single_threaded_children:
    """
    Keep each child process on one BLAS/OpenMP thread to avoid oversubscription.
    Spawned children import numpy during startup, so set these variables in the parent.
    """
    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: '1' for k in _THREAD_VARS})

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def stage3_worker_count(config, n_channels):
    """Stage 3 channel workers, capped by the allocated CPU count."""
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
    n = config.get('stage3_n_workers') or n_channels
    return max(1, min(int(n), n_channels, cpus))


def run_stage3_channel_pool(routing, n_workers, src_dir, global_2d_dir, channel_3d_dir,
                            geom, zl_params, log_dir):
    """Run global 2D stitching and Z-Link for each channel; return results by channel ID."""
    def _args(ch):
        return (ch, src_dir[ch['id']] if isinstance(src_dir, dict) else src_dir, global_2d_dir, channel_3d_dir, geom,
                zl_params['soma' if ch.get('type', 'soma') == 'soma' else 'tf'])

    logging.info(f"阶段 3: {len(routing)} 个通道的拼接 + Z-Link，{n_workers} 个进程并行")
    if n_workers <= 1:
        return {ch['id']: stitch_and_link_channel(*_args(ch)) for ch in routing}
    results = {}
    with _single_threaded_children(), ProcessPoolExecutor(
            max_workers=n_workers, mp_context=mp.get_context('spawn'),
            initializer=setup_logging, initargs=(log_dir,)) as pool:
        futs = {pool.submit(stitch_and_link_channel, *_args(ch)): ch['id'] for ch in routing}
        for fut in as_completed(futs):
            try:
                results[futs[fut]] = fut.result()
            except Exception:
                logging.error(f"❌ [3] 通道 {futs[fut]} 拼接/Z-Link 失败，终止作业。"
                              "已完成通道的 checkpoint 保留，修复后重新提交即可续跑。")
                for f in futs:
                    f.cancel()
                raise
    return results


def _tile_aligned(tile_name, det_dir, align_dir, routing, settings):
    """Completion check of one tile for whichever alignment mode the settings select."""
    if settings.get('nucleus_first'):
        return nucleus_align.tile_done(tile_name, det_dir, align_dir, routing, settings)
    return tile_alignment_done(tile_name, det_dir, align_dir, routing)


def run_align_pool(tile_paths, n_workers, det_dir, align_dir, routing, settings, windows=None):
    """
    Stage 2.5 aligns one tile per CPU task and returns missing detection CSV paths.
    Abort on any tile error; completed offset JSON files allow a later run to resume.
    """
    if not tile_paths:
        return []
    missing = []
    with _single_threaded_children(), ProcessPoolExecutor(
            max_workers=n_workers, mp_context=mp.get_context('spawn')) as pool:
        fn = nucleus_align.align_tile if settings.get('nucleus_first') else align_tile
        futs = {pool.submit(fn, p, det_dir, align_dir, routing, settings,
                            (windows or {}).get(os.path.basename(p))): p for p in tile_paths}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Pre-Align Tiles"):
            try:
                missing.extend(fut.result())
            except Exception:
                logging.error(f"❌ [2.5] Tile {os.path.basename(futs[fut])} 对齐失败，终止作业。"
                              "已完成的 tile 保留，修复后重新提交即可续跑。")
                for f in futs:
                    f.cancel()
                raise
    return missing


def compute_sample_windows(tile_paths, anchor_root, channel_roots, settings, align_dir):
    """Non-blank windows/ranges for the tiles still to align, merged into _sample_windows.json.

    nonblank_center uses start/stop; soma_dense uses first/last_nonblank as its bounds.
    """
    windows = tile_windows(tile_paths, anchor_root, channel_roots,
                           settings['sample_z_center_count'], settings['blank_image_max_bytes'])
    path = os.path.join(align_dir, WINDOW_FILE)
    saved = {}
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as handle:
            saved = json.load(handle)
    saved.update(windows)
    atomic_json(path, saved)
    empty = sorted(t for t, w in windows.items() if w['start'] is None)
    logging.info(f"  [2.5] 非黑图窗口（< {settings['blank_image_max_bytes']} 字节算黑图）: "
                 f"{len(windows) - len(empty)} 个 tile 有组织，{len(empty)} 个无组织（偏移记 0）")
    if empty:
        logging.info(f"    无组织: {', '.join(empty[:20])}{' ...' if len(empty) > 20 else ''}")
    return windows


def write_fusion_summary(tile_names, channels, fusion_dir):
    """Aggregate all tile manifests, including tiles skipped during resume."""
    rows = []
    totals = {ch['id']: {'n_low': 0, 'n_high': 0,
                         'n_fused': 0, 'n_matched': 0}
              for ch in channels}
    for tile in tile_names:
        for channel in channels:
            cid = channel['id']
            manifest = os.path.join(
                fusion_dir, f"{tile}_{cid}_fusion_manifest.json")
            with open(manifest, encoding='utf-8') as handle:
                counts = json.load(handle)['metadata']
            row = {'channel': cid, 'tile': tile, **counts}
            row['n_matched'] = counts['n_low'] + counts['n_high'] - counts['n_fused']
            rows.append(row)
            for key in totals[cid]:
                totals[cid][key] += row[key]
    rows.extend({'channel': cid, 'tile': 'TOTAL', **counts}
                for cid, counts in totals.items())
    summary_path = os.path.join(fusion_dir, 'fusion_summary.csv')
    atomic_write_csv(pd.DataFrame(rows), summary_path)
    return summary_path


def filter_input_signature(source, settings):
    return {'source': file_stamp(source, with_hash=True), 'settings': settings}


def run_contrast_stage(tile_names, contrast_filter, raw_dir):
    """Stage 2.2: per-detection ring SNR for contrast-filtered channels, one tile per CPU task."""
    contrast_dir = os.path.join(raw_dir, CONTRAST_SUBDIR)
    settings = contrast_settings()
    missing = [os.path.join(raw_dir, f"{tile}_{cid}_{kind}.csv")
               for cid in contrast_filter for tile in tile_names for kind in ('result', 'instances')
               if not os.path.isfile(os.path.join(raw_dir, f"{tile}_{cid}_{kind}.csv"))]
    if missing:
        raise FileNotFoundError(f"Stage 2.2 needs {len(missing)} raw/instance CSV(s); first: {missing[0]}")
    todo = [(tile, cid) for cid in contrast_filter for tile in tile_names
            if not contrast_ready(tile, cid, raw_dir, contrast_dir, settings)]
    if not todo:
        logging.info("✔️ Checkpoint 2.2 达成: SNR 表已是最新 (%s)。", ', '.join(contrast_filter))
        return
    os.makedirs(contrast_dir, exist_ok=True)
    n_workers = max(1, min(len(todo), int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))))
    logging.info("阶段 2.2: 计算 %s 个 tile×通道的局部 SNR，%s 个 CPU 进程并行", len(todo), n_workers)
    with _single_threaded_children(), ProcessPoolExecutor(
            max_workers=n_workers, mp_context=mp.get_context('spawn')) as pool:
        futs = {pool.submit(run_contrast_tile, tile, cid, raw_dir, contrast_dir, settings): (tile, cid)
                for tile, cid in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Contrast SNR"):
            tile, cid = futs[fut]
            try:
                _, n_boxes, n_snr = fut.result()
            except Exception:
                logging.error(f"❌ [2.2] Tile {tile} {cid} SNR 计算失败，终止作业。已完成的 tile 保留。")
                for f in futs:
                    f.cancel()
                raise
            logging.info("[2.2][%s][%s] %s boxes, %s with SNR", tile, cid, n_boxes, n_snr)


def contrast_step(contrast_filter, raw_dir, tile, channel_id):
    """Signature part and filter callback for a contrast-filtered channel, else (None, None)."""
    if channel_id not in contrast_filter:
        return None, None
    contrast_csv, _ = contrast_paths(os.path.join(raw_dir, CONTRAST_SUBDIR), tile, channel_id)
    raw_csv = os.path.join(raw_dir, f"{tile}_{channel_id}_result.csv")
    params = contrast_filter[channel_id]
    signature = snr_filter_signature(contrast_csv, params, contrast_settings())
    return signature, lambda kept, rejected, stats: apply_snr_filter(
        kept, rejected, stats, contrast_csv, raw_csv, params)


def prepare_alignment_inputs(config, tile_names, detect_routing, raw_dir, filtered_dir):
    """Filter raw tile detections before estimating pre-align channel shifts."""
    os.makedirs(filtered_dir, exist_ok=True)
    contrast_filter = resolve_snr_filter(config)
    logical_channels = {ch['id']: ch for ch in config['channels_routing']}
    for ch in config['channels_routing']:
        if ch.get('double_exposure'):
            logical_channels[ch['second_intensity_id']] = ch
    jobs = [(tile, ch) for tile in tile_names for ch in detect_routing]
    params_by_channel = {
        ch['id']: resolve_filter_params(config, logical_channels[ch['id']])
        for ch in detect_routing
    }
    fragment_by_channel = {
        ch['id']: resolve_patch_fragment(config, logical_channels[ch['id']])
        for ch in detect_routing
    }
    filter_signature = {
        "schema_version": FILTER_SCHEMA_VERSION, "params": params_by_channel,
        "filter_code_sha256": file_sha256(os.path.join(
            project_root, 'src', 'core', 'detection_filter.py')),
    }
    settings_file = os.path.join(filtered_dir, "_filter_settings.json")
    missing = [os.path.join(raw_dir, f"{tile}_{ch['id']}_result.csv")
               for tile, ch in jobs
               if not os.path.isfile(os.path.join(raw_dir, f"{tile}_{ch['id']}_result.csv"))]
    if missing:
        raise FileNotFoundError(
            f"Pre-align filtering needs {len(missing)} raw detection CSV(s); "
            f"first missing: {missing[0]}")
    for tile, ch in tqdm(jobs, desc="Filter raw tiles for alignment"):
        name = f"{tile}_{ch['id']}_result.csv"
        target = os.path.join(filtered_dir, name)
        rejected_path = os.path.join(
            filtered_dir, f"{tile}_{ch['id']}_rejected.csv")
        source = os.path.join(raw_dir, name)
        manifest_path = os.path.join(
            filtered_dir, f"{tile}_{ch['id']}_filter_manifest.json")
        contrast_signature, snr_filter = contrast_step(contrast_filter, raw_dir, tile, ch['id'])
        settings = {'stage': 'pre_align_filter',
                    'params': params_by_channel[ch['id']],
                    'filter_settings': filter_signature}
        if contrast_signature is not None:
            settings['contrast_filter'] = contrast_signature
        fragment = fragment_by_channel[ch['id']]
        if fragment is not None:
            fragment_paths = fragment_candidate_paths(raw_dir, tile, [ch['id']])
            settings['patch_fragment'] = fragment_signature(fragment, fragment_paths)
        signature = filter_input_signature(source, settings)
        if output_manifest_valid(manifest_path, signature):
            continue
        if os.path.isfile(target) and any((Path(filtered_dir).parent / '3_2d_aligned').glob(f'{tile}_*_result.csv')):
            raise ValueError(f'Filtered checkpoint conflicts with saved alignment: {target}. '
                             'Archive affected alignment/downstream results before refiltering.')
        params = params_by_channel[ch['id']]
        raw = provenance_columns(pd.read_csv(source), tile, ch['id'])
        filtered, stats, rejected = filter_detection_df(
            raw, params, return_stats=True, return_rejected=True, context=source)
        if fragment is not None:
            filtered, rejected, stats = suppress_patch_fragments(
                filtered, rejected, stats, fragment_paths, fragment)
        if snr_filter is not None:
            filtered, rejected, stats = snr_filter(filtered, rejected, stats)
        atomic_write_csv(filtered, target)
        atomic_write_csv(rejected, rejected_path)
        write_output_manifest(manifest_path, [target, rejected_path], signature)
        logging.info("[2.25][%s][%s] %s -> %s", tile, ch['id'],
                     stats['before'], stats['after'])

    part = settings_file + ".part"
    with open(part, "w", encoding="utf-8") as handle:
        json.dump({**filter_signature, **({'contrast_filter': contrast_filter} if contrast_filter else {})},
                  handle, indent=2)
    os.replace(part, settings_file)



def validate_reused_provenance(previous, current, derived, model_hashes):
    """Prevent old checkpoints from being relabeled with changed input settings."""
    raw_dir = derived['pATH_DET_RES']
    tracked_dir = derived['pATH_CHANNEL_3D']
    has_raw = os.path.isdir(raw_dir) and any(
        name.endswith('_result.csv') for name in os.listdir(raw_dir))
    has_tracks = os.path.isdir(tracked_dir) and any(
        name.endswith('_3d_tracked.pkl') for name in os.listdir(tracked_dir))
    if not (has_raw or has_tracks):
        return
    if previous is None:
        logging.warning("Adopting legacy checkpoints with current configuration.")
        return
    if has_raw:
        keys = ('models', 'model_classes', 'pipeline_mode')
        changed = [key for key in keys if previous.get(key) != current.get(key)]
        def detection_routing(cfg):
            active = [ch for ch in cfg.get('channels_routing', []) if ch.get('active', True)]
            return [{k: ch.get(k) for k in ('id', 'model', 'type', 'dir_key')}
                    for ch in expand_double_exposure_channels(active)]
        if detection_routing(previous) != detection_routing(current):
            changed.append('detection channel routing')
        if raw_detection_settings(previous) != raw_detection_settings(current):
            changed.append('detection_params (inference only)')
        old_hashes = (previous.get('provenance') or {}).get('model_sha256')
        models = current.get('models')
        if (old_hashes is not None and
                comparable_model_fingerprints(old_hashes, models) !=
                comparable_model_fingerprints(model_hashes, models)):
            changed.append('model_content')
        if changed:
            raise ValueError(
                "Raw detections were produced with different settings/model "
                f"content ({', '.join(changed)}). Use a new result directory or "
                "regenerate the affected checkpoints.")
        if old_hashes is None:
            logging.warning("Legacy raw checkpoints have no model-content fingerprint.")
    if has_tracks and previous.get('z_linker') != current.get('z_linker'):
        logging.info("Z-link settings changed; Stage 3 manifest will rebuild tracks.")


def validate_global_checkpoints(derived, tile_names, routing):
    """Report stale channel outputs; Stage 3 will verify and rebuild them."""
    stale = set()
    for ch in routing:
        cid = ch['id']
        source_times = [
            os.path.getmtime(os.path.join(
                downstream_directory(derived, ch), f"{tile}_{cid}_result.csv"))
            for tile in tile_names
        ]
        newest = max(source_times, default=0)
        global_csv = os.path.join(derived['pATH_GLOBAL_2D'], f"{cid}_2d_global.csv")
        tracked = os.path.join(derived['pATH_CHANNEL_3D'], f"{cid}_3d_tracked.pkl")
        if os.path.isfile(global_csv) and os.path.getmtime(global_csv) < newest:
            stale.add(cid)
        if os.path.isfile(tracked) and (
                not os.path.isfile(global_csv)
                or os.path.getmtime(tracked) < os.path.getmtime(global_csv)):
            stale.add(cid)
    if stale:
        logging.warning("Stage 3 checkpoint(s) stale and scheduled for rebuild: %s",
                        ', '.join(sorted(stale)))
    return stale



def stage4_input_signature(derived, routing, config, geometry_source=None):
    return {
        "channels": [ch["id"] for ch in routing if ch.get("active", True)],
        "geometry_source": (file_stamp(geometry_source, with_hash=True)
                            if geometry_source else None),
        "z_linker": config.get("z_linker", {}),
        "calibration_um": {
            "xy": config.get("detection_params", {}).get("xy_resolution_um", 0.65),
            "z": config.get("detection_params", {}).get("z_resolution_um", 8.0),
        },
        "coloc_code_sha256": {
            name: file_sha256(os.path.join(project_root, name))
            for name in ('scripts/run_inference.py', 'src/core/stitcher.py',
                         'src/core/coloc_sources.py')
        },
        "filtered_inputs": {
            ch["id"]: {
                name: file_stamp(os.path.join(downstream_directory(derived, ch), name),
                                 with_hash=True)
                for name in sorted(os.listdir(downstream_directory(derived, ch)))
                if name.endswith(f"_{ch['id']}_result.csv")
            }
            for ch in routing if ch.get("active", True)
        },
        "stage3_manifests": {
            ch["id"]: file_stamp(path, with_hash=True)
            if os.path.isfile(path) else None
            for ch in routing if ch.get("active", True)
            for path in [os.path.join(
                derived["pATH_CHANNEL_3D"], f"{ch['id']}_stage3_manifest.json")]
        },
        "stage3_outputs": {
            ch["id"]: {
                name: file_stamp(path, with_hash=True)
                if os.path.isfile(path) else None
                for name, path in (
                    ('global_2d', os.path.join(derived['pATH_GLOBAL_2D'],
                                               f"{ch['id']}_2d_global.csv")),
                    ('stitch_decisions', os.path.join(derived['pATH_GLOBAL_2D'],
                                                       f"{ch['id']}_stitch_decisions.csv")),
                    ('track_summary', os.path.join(derived['pATH_CHANNEL_3D'],
                                                    f"{ch['id']}_3d_tracked.csv")),
                    ('track_members', os.path.join(derived['pATH_CHANNEL_3D'],
                                                    f"{ch['id']}_track_members.csv")),
                    ('track_rejections', os.path.join(derived['pATH_CHANNEL_3D'],
                                                       f"{ch['id']}_track_rejections.csv")),
                )
            }
            for ch in routing if ch.get("active", True)
        },
        "tracks": {
            ch["id"]: file_stamp(path) if os.path.isfile(path) else None
            for ch in routing if ch.get("active", True)
            for path in [os.path.join(
                derived["pATH_CHANNEL_3D"], f"{ch['id']}_3d_tracked.pkl")]
        },
    }


def detection_slots(num_gpus, workers_per_gpu):
    """GPU id for each concurrent detection process, interleaved so the first
    processes start on different GPUs. Without a GPU there is one CPU slot."""
    if isinstance(workers_per_gpu, bool) or not isinstance(workers_per_gpu, int) or workers_per_gpu < 1:
        raise ValueError(f"detection_workers_per_gpu must be an integer >= 1, got {workers_per_gpu!r}")
    if num_gpus < 1:
        return [None]
    return [gpu for _ in range(workers_per_gpu) for gpu in range(num_gpus)]


def run_detection_pool(tasks, gpu_ids, config):
    """Run tile detection with one slot per entry of gpu_ids and a fresh process for each tile.

    gpu_ids may repeat a GPU (detection_workers_per_gpu > 1): one tile process mostly waits on
    image reads and CPU pre/post-processing, so several can share a GPU.

    Persistent TF/StarDist workers can leak memory during long runs and be killed by OOM.
    Python 3.10 ProcessPoolExecutor lacks max_tasks_per_child; mp.Pool restarts failed
    workers indefinitely, so this stage schedules fresh processes directly.
    Stop remaining workers and fail the job if any child exits unsuccessfully.
    Completed tile CSVs remain available for a resumed run after the issue is fixed.
    """
    ctx = mp.get_context('spawn')
    pending = list(tasks)
    free_gpus = list(gpu_ids)
    running = {}  # sentinel -> (process, gpu_id, tile_name)
    try:
        with tqdm(total=len(pending), desc="Tile Processing", position=0, leave=True) as pbar:
            while pending or running:
                while pending and free_gpus:
                    task, gpu_id = pending.pop(0), free_gpus.pop(0)
                    p = ctx.Process(target=run_tile_process, args=(config, gpu_id, task))
                    p.start()
                    running[p.sentinel] = (p, gpu_id, os.path.basename(task[1]))

                for sentinel in mp.connection.wait(list(running)):
                    p, gpu_id, tile_name = running.pop(sentinel)
                    p.join()
                    if p.exitcode != 0:
                        if p.exitcode < 0:
                            logging.error(f"❌ Tile {tile_name} 的检测进程被信号 {-p.exitcode} 杀死"
                                          "（SIGKILL=9 通常是内存不足），终止作业。已完成的 tile 保留，修复后重新提交即可续跑。")
                        else:
                            logging.error(f"❌ Tile {tile_name} 检测进程异常退出（exit code {p.exitcode}，"
                                          "堆栈见 .err），终止作业。已完成的 tile 保留，修复后重新提交即可续跑。")
                        raise RuntimeError(f"Tile {tile_name} detection process failed (exitcode={p.exitcode})")
                    free_gpus.append(gpu_id)
                    pbar.update(1)
    finally:
        for p, _, _ in running.values():
            if p.is_alive():
                p.terminate()
        for p, _, _ in running.values():
            p.join()


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    start_time = time.time()
    # ==========================================
    # Stage 1: load configuration and build and validate output paths.
    # ==========================================
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load the base configuration as JSON.
    parser = argparse.ArgumentParser(description='Brain detector inference pipeline.')
    parser.add_argument(
        '--config',
        default=os.path.join(project_root, 'config', 'config.json'),
        help='Path to config.json (default: <project_root>/config/config.json)',
    )
    parser.add_argument('--stop-after-step', help='Stop after a named step or stage number; none runs all steps')
    qc_switch = parser.add_mutually_exclusive_group()
    qc_switch.add_argument('--alignment-qc', dest='alignment_qc', action='store_true')
    qc_switch.add_argument('--no-alignment-qc', dest='alignment_qc', action='store_false')
    parser.add_argument('--workers-per-gpu', type=int,
                        help='Detection tile processes per GPU (overrides config detection_workers_per_gpu; default 1)')
    parser.add_argument('--require-detection-done', action='store_true',
                        help='Fail instead of running Stage 2 detection when raw CSVs are missing (CPU-only jobs)')
    parser.set_defaults(alignment_qc=None)
    args = parser.parse_args()
    config = expand_result_date(load_config(args.config))
    if args.workers_per_gpu is not None:
        config['detection_workers_per_gpu'] = args.workers_per_gpu
    config.setdefault('detection_workers_per_gpu', 1)
    detection_slots(1, config['detection_workers_per_gpu'])  # validate before any work
    if args.stop_after_step is not None:
        config['stop_after_step'] = None if args.stop_after_step.lower() == 'none' else args.stop_after_step
    if args.alignment_qc is not None:
        config.setdefault('qc', {}).setdefault('alignment', {})['enabled'] = args.alignment_qc
    resolve_stop_step(config)
    config['device'] = device
    paths = config['paths']
    dp = config['detection_params']

    base_res_path = paths.get('pATHRESULT')
    if not base_res_path:
        raise ValueError("❌ 配置文件中缺失 pATHRESULT 输出根目录！")
        
    pipeline_mode = config.get('pipeline_mode', 'post_align')  # "post_align" | "pre_align"
    config.pop('start_from_stage', None)  # obsolete; all runs resume automatically
    pre_align_cfg = config.get('pre_align_params', {})
    tile_position_cfg = config.get('tile_position_params', {})
    solve_tile_positions = pipeline_mode == 'pre_align' and tile_position_cfg.get('enabled', False)
    migrate_result_layout(base_res_path)
    if solve_tile_positions:
        frame = tile_position_frame(config)
        frame_dir_key = next(ch['dir_key'] for ch in config['channels_routing']
                             if ch.get('active', True) and ch['id'] == frame)
        paths['pATHXML'] = os.path.join(paths[frame_dir_key], 'xml_merging.xml')
    derived = result_paths(base_res_path)
    # Attach derived paths for worker.py and downstream stages.
    config['derived_paths'] = derived

    # Create all required directories.
    os.makedirs(base_res_path, exist_ok=True)
    for p_key, p_path in derived.items():
        if p_key == 'pATH_DET_FILTERED' and pipeline_mode == 'pre_align' and not any(ch.get('double_exposure') for ch in config['channels_routing'] if ch.get('active', True)):
            continue
        if p_key == 'pATH_DET_FUSED' and not any(ch.get('double_exposure') for ch in config['channels_routing'] if ch.get('active', True)):
            continue
        if not p_path.lower().endswith(('.txt', '.csv')):
            os.makedirs(p_path, exist_ok=True)

    setup_logging(base_res_path)
    logging.info("Starting Multi-Channel Inference...")
    logging.info(f"Device: {device.upper()}, Pipeline mode: {pipeline_mode.upper()}")

    # Resolve channel routing and the anchor channel.
    routing_config = [ch for ch in config.get('channels_routing', []) if ch.get('active', True)]
    if not routing_config:
        raise ValueError("❌ 配置文件中没有任何激活的通道路由 (channels_routing)！")
        
    anchor_ch = routing_config[0]
    anchor_dir = paths.get(anchor_ch['dir_key'])

    # Resolve and validate pre-align settings before detection to catch configuration
    # errors or conflicts with existing alignment results early.
    align_settings = None
    contrast_filter = resolve_snr_filter(config)
    if pipeline_mode == 'pre_align':
        align_settings = nucleus_align.resolve_nucleus_first(
            config, resolve_window_mode(config, resolve_align_settings(config, routing_config)))
        align_settings['input_stage'] = 'filtered_2d_v1'
        align_settings['filter_params'] = {
            ch['id']: resolve_filter_params(config, ch) for ch in routing_config
        }
        if contrast_filter:
            align_settings['contrast_filter'] = contrast_filter
        validate_measurement_source(derived['pATH_ALIGN_OFFSETS'], align_settings)
        check_align_settings(derived['pATH_ALIGN_OFFSETS'], align_settings)
        validate_stitching_xml_frame(paths.get('pATHXML'), align_settings['stitching_reference_channel'])
        logging.info(f"Stitching frame: {align_settings['stitching_reference_channel']}")
        logging.info(f"Pre-align 参考通道: {align_settings['reference_channel']}，"
                     f"TF 对齐方式: {align_settings['tf_align_mode']}")

    # Expand double-exposure channels for Stage 2 detection.
    # Later stages use the original routing configuration because fusion
    # represents both exposures as one logical channel.
    detect_routing_config = expand_double_exposure_channels(routing_config)
    config['channels_routing_detect'] = detect_routing_config

    # Discover the full expected tile set from image directory names. This does
    # not load images and cannot silently omit a tile with no raw CSV yet.
    anchor_ch_id = anchor_ch['id']
    if os.path.isdir(anchor_dir):
        dirnames, pATHTILE_all = listTile(anchor_dir)
    else:
        logging.warning('Image root unavailable; discovering existing tiles from raw CSVs.')
        dirnames, pATHTILE_all = listTile_from_local_csvs(
            derived['pATH_DET_RES'], anchor_ch_id, anchor_dir)
    if not pATHTILE_all:
        raise ValueError('No tiles found in images or saved raw detections')
    logging.info('Automatic resume: checking %s tiles', len(pATHTILE_all))

    previous = resume_config(base_res_path, config, args.config)
    if previous.get('resume_bootstrap'):
        config['resume_bootstrap'] = previous['resume_bootstrap']
    model_hashes = model_fingerprints(config.get('models'), project_root)
    validate_reused_provenance(previous, config, derived, model_hashes)
    if align_settings is not None:
        validate_cached_geometry(previous, config, base_res_path, align_settings)

    config['downstream_layout_version'] = 2
    save_run_metadata(config, start_time, model_hashes=model_hashes)
    derived['channel_sources'] = channel_sources(config, derived)

    # Select the requested tile range.
    sTARTID = dp.get('sTARTID') or 1
    eNDID = dp.get('eNDID') or len(pATHTILE_all)
    target_indices = list(range(sTARTID - 1, eNDID))
    pATHTILE = [pATHTILE_all[i] for i in target_indices]

    pATHTILE_all = pATHTILE

    stop_after(config, 'setup')

    # TeraStitcher XML is needed only for global stitching in Stage 3.
    # Detection and tile-level alignment/filtering can run before stitching finishes.

    # ==========================================
    # Stage 2: tile-level detection with checkpoints.
    # ==========================================
    tasks_to_run = []
    for i, path in enumerate(pATHTILE):
        tile_name = os.path.split(path)[-1]
        all_done = all(
            os.path.exists(os.path.join(derived['pATH_DET_RES'], f"{tile_name}_{ch['id']}_result.csv"))
            for ch in detect_routing_config
        )
        if not all_done:
            tasks_to_run.append((i, path, config))

    if tasks_to_run and args.require_detection_done:
        raise RuntimeError(
            f"{len(tasks_to_run)} tile(s) still need Stage 2 detection "
            f"(first: {os.path.basename(tasks_to_run[0][1])}); run the GPU detection job first.")
    if tasks_to_run:
        for ch in detect_routing_config:
            if not os.path.isdir(paths.get(ch['dir_key'], '')):
                raise FileNotFoundError(f"Missing images needed to complete detections: {ch['id']}")
        num_gpus = torch.cuda.device_count()
        gpu_ids = detection_slots(num_gpus, config['detection_workers_per_gpu'])
        logging.info(f"阶段 2: 发现 {len(tasks_to_run)} 个缺失结果，启动 {len(gpu_ids)} 个进程 "
                     f"({num_gpus} GPU × {config['detection_workers_per_gpu']} 进程/GPU)...")
        run_detection_pool(tasks_to_run, gpu_ids, config)
    else:
        logging.info("✔️ Checkpoint 1 达成: 所有 Tile 检测完成。")

    # Only check that raw checkpoints exist. Full manifest validation
    # (CSV hashes + a stat per TIFF) is too slow on /rsstu; use
    # validate_raw_input_manifest manually when input changes are suspected.
    _missing_raw = [
        os.path.join(derived['pATH_DET_RES'], f"{os.path.basename(p)}_{ch['id']}_result.csv")
        for p in pATHTILE for ch in detect_routing_config
        if not os.path.isfile(os.path.join(
            derived['pATH_DET_RES'], f"{os.path.basename(p)}_{ch['id']}_result.csv"))]
    if _missing_raw:
        raise FileNotFoundError(
            f"{len(_missing_raw)} raw detection CSV(s) missing; first: {_missing_raw[0]}")

    stop_after(config, 'detection')
    # ==========================================
    # Stage 2.2: local-contrast SNR for channels listed in contrast_filter (read by the filters).
    # ==========================================
    if contrast_filter:
        run_contrast_stage([os.path.basename(p) for p in pATHTILE_all], contrast_filter,
                           derived['pATH_DET_RES'])
    # ==========================================
    # Stage 2.5: align channel point clouds in pre-align mode.
    # ==========================================
    if pipeline_mode == 'pre_align':
        prepare_alignment_inputs(
            config, [os.path.basename(p) for p in pATHTILE_all],
            detect_routing_config, derived['pATH_DET_RES'],
            derived['pATH_DET_PREALIGN_FILTERED'])
    stop_after(config, 'filtering')

    if pipeline_mode == 'pre_align':
        align_done_flag = os.path.join(derived['pATH_ALIGN_OFFSETS'], "_align_done.flag")
        if (os.path.exists(align_done_flag) and all(
                _tile_aligned(os.path.basename(p),
                              derived['pATH_DET_PREALIGN_FILTERED'],
                              derived['pATH_ALIGN_OFFSETS'], routing_config, align_settings)
                for p in pATHTILE_all)):
            logging.info("✔️ Checkpoint 2.5 达成: 通道点云对齐已完成，直接读取对齐结果。")
        else:
            logging.info("阶段 2.5: 开始点云通道对齐 (pre_align 模式)...")
            os.makedirs(derived['pATH_ALIGN_OFFSETS'], exist_ok=True)

            save_align_settings(derived['pATH_ALIGN_OFFSETS'], align_settings)

            routing_cfg_align = [ch for ch in config.get('channels_routing', []) if ch.get('active', True)]

            # Skip completed tiles; the offsets JSON is written last as a completion marker.
            todo = [p for p in pATHTILE
                    if not _tile_aligned(os.path.basename(p), derived['pATH_DET_PREALIGN_FILTERED'],
                                         derived['pATH_ALIGN_OFFSETS'], routing_cfg_align, align_settings)]
            sample_windows = None
            if align_settings.get('sample_z_mode') in ('nonblank_center', 'soma_dense') and todo:
                sample_windows = compute_sample_windows(
                    todo, anchor_dir, [paths[ch['dir_key']] for ch in detect_routing_config],
                    align_settings, derived['pATH_ALIGN_OFFSETS'])
            n_workers = align_worker_count(pre_align_cfg, len(todo))
            logging.info(f"  [2.5] {len(pATHTILE) - len(todo)} 个 tile 已完成，剩余 {len(todo)} 个，"
                         f"{n_workers} 个 CPU 进程并行（纯 CPU 计算，不占 GPU）")
            missing_csvs = run_align_pool(todo, n_workers, derived['pATH_DET_PREALIGN_FILTERED'],
                                          derived['pATH_ALIGN_OFFSETS'], routing_cfg_align, align_settings,
                                          sample_windows)

            if align_settings.get('nucleus_first') and not missing_csvs:
                filled = nucleus_align.fill_unmeasured(
                    [os.path.basename(p) for p in pATHTILE_all], derived['pATH_DET_PREALIGN_FILTERED'],
                    derived['pATH_ALIGN_OFFSETS'], routing_cfg_align, align_settings)
                for tile, channels in sorted(filled.items()):
                    logging.info(f"  [2.5] {tile}: {channels} not measurable, given the sample median shift")
            if missing_csvs:
                raise RuntimeError(
                    f"❌ [2.5] {len(missing_csvs)} 个检测 CSV 缺失，对齐结果不完整，未写完成标记。"
                    f"请先补齐 Stage 2 检测后重跑。示例: {missing_csvs[:3]}"
                )
            # Write the completion marker.
            open(align_done_flag, 'w').close()
            logging.info("✔️ [2.5] 所有 Tile 点云对齐完成。")

    # ==========================================
    # Stage 2.6: dual-exposure intensity fusion.
    # Input: aligned filtered CSVs (pre_align) or raw CSVs (post_align).
    # Fusion feeds the final filtered tile directory used by Stage 3.
    # ==========================================
    if pipeline_mode == 'pre_align':
        validate_alignment_frame(
            derived['pATH_ALIGN_OFFSETS'],
            [os.path.basename(p) for p in pATHTILE_all],
            [ch['id'] for ch in routing_config],
            align_settings['stitching_reference_channel'],
        )

    stop_after(config, 'alignment')
    from src.qc.run_qc import run_alignment_stage
    qc_report = run_alignment_stage(config, base_res_path,
                                    [os.path.basename(p) for p in pATHTILE_all])
    if config.get('stop_after_step') == 'alignment_qc' and qc_report['status'] == 'failed':
        raise RuntimeError('Alignment QC failed; see qc/alignment/run_details.json')
    stop_after(config, 'alignment_qc')

    _de_channels = [ch for ch in routing_config if ch.get('double_exposure')]
    _tile_names_all = [os.path.split(p)[-1] for p in pATHTILE_all]

    if not _de_channels:
        logging.info("⏭️ [2.6] 未配置任何 double_exposure 通道，跳过融合阶段。")
    else:
        _fusion_src = (derived['pATH_ALIGN_OFFSETS']
                       if pipeline_mode == 'pre_align'
                       else derived['pATH_DET_RES'])
        _fusion_dst = derived['pATH_DET_FUSED']

        def _fusion_signature(tile, channel):
            ids = (channel['id'], channel['second_intensity_id'])
            paths = [os.path.join(_fusion_src, f"{tile}_{cid}_result.csv")
                     for cid in ids]
            missing = [path for path in paths if not os.path.isfile(path)]
            if missing:
                raise FileNotFoundError(
                    f"Dual-exposure fusion requires both inputs; missing {missing}")
            return {
                'channel': channel['id'],
                'iou_threshold': channel.get('fusion_iou_thresh', 0.3),
                'inputs': {path: file_stamp(path, with_hash=True)
                           for path in paths},
                'fusion_code_sha256': source_sha256(stitcher, stitcher.FUSION_CODE),
            }

        def _fusion_manifest(tile, channel):
            return os.path.join(
                _fusion_dst, f"{tile}_{channel['id']}_fusion_manifest.json")

        def _fusion_ready(tile, channel):
            output = os.path.join(
                _fusion_dst, f"{tile}_{channel['id']}_result.csv")
            return output_manifest_valid(
                _fusion_manifest(tile, channel),
                _fusion_signature(tile, channel))

        _fusion_done = all(
            _fusion_ready(tn, ch)
            for tn in _tile_names_all for ch in _de_channels
        )
        if _fusion_done:
            logging.info("✔️ Checkpoint 2.6 达成: 融合后 tile CSV 已全部存在。")
        else:
            logging.info(f"阶段 2.6: 融合 {len(_de_channels)} 个双曝光通道 ...")
            for _tn in tqdm(_tile_names_all, desc="Fuse dual-intensity tiles"):
                for ch in _de_channels:
                    ch_id = ch['id']
                    second_id = ch['second_intensity_id']
                    out_csv = os.path.join(_fusion_dst, f"{_tn}_{ch_id}_result.csv")
                    if _fusion_ready(_tn, ch):
                        continue
                    low_csv  = os.path.join(_fusion_src, f"{_tn}_{ch_id}_result.csv")
                    high_csv = os.path.join(_fusion_src, f"{_tn}_{second_id}_result.csv")
                    low_df  = pd.read_csv(low_csv)  if os.path.isfile(low_csv)  else pd.DataFrame(columns=[
                        "slice_name", "x1", "y1", "x2", "y2", "class", "score", "mean", "z"])
                    high_df = pd.read_csv(high_csv) if os.path.isfile(high_csv) else pd.DataFrame(columns=[
                        "slice_name", "x1", "y1", "x2", "y2", "class", "score", "mean", "z"])
                    low_df = provenance_columns(low_df, _tn, ch_id)
                    high_df = provenance_columns(high_df, _tn, second_id)

                    fused_df, n_low, n_high, n_fused = fuse_dual_intensity_2d(
                        low_df, high_df, iou_thresh=ch.get('fusion_iou_thresh', 0.3)
                    )
                    atomic_write_csv(fused_df, out_csv)
                    write_output_manifest(
                        _fusion_manifest(_tn, ch), [out_csv],
                        _fusion_signature(_tn, ch),
                        metadata={'n_low': n_low, 'n_high': n_high,
                                  'n_fused': n_fused})

                    n_matched = n_low + n_high - n_fused
                    logging.info(f"  [2.6][{ch_id}] tile={_tn}: low={n_low} high={n_high} "
                                 f"-> fused={n_fused} (matched={n_matched})")

        write_fusion_summary(_tile_names_all, _de_channels, _fusion_dst)


    stop_after(config, 'fusion')

    # ==========================================
    # Stage 2.75: publish filtered, aligned tile CSVs for Stage 3.
    # Regular pre-align channels read 3_2d_aligned directly; only fused/post-align inputs are filtered here.
    # ==========================================
    _filter_params_by_channel = {
        ch['id']: resolve_filter_params(config, ch) for ch in routing_config
    }
    _filter_signature = {
        'schema_version': FILTER_SCHEMA_VERSION,
        'pipeline_mode': pipeline_mode,
        'input_stage': 'aligned_filtered_v1' if pipeline_mode == 'pre_align' else 'raw_v1',
        'params': _filter_params_by_channel,
        'filter_code_sha256': file_sha256(os.path.join(
            project_root, 'src', 'core', 'detection_filter.py')),
    }
    _filter_dst = derived['pATH_DET_FILTERED']
    _final_filter_channels = [ch for ch in routing_config
                              if pipeline_mode != 'pre_align' or ch.get('double_exposure')]
    if _final_filter_channels:
        os.makedirs(_filter_dst, exist_ok=True)
    _filter_settings_file = os.path.join(_filter_dst, "_filter_settings.json")
    _tile_names_all = [os.path.split(p)[-1] for p in pATHTILE_all]
    _expected_filter_inputs = [
        (_tn, _ch, source_dir_for_channel(derived, pipeline_mode, _ch))
        for _tn in _tile_names_all for _ch in _final_filter_channels
    ]
    _missing_sources = [
        os.path.join(_src, f"{_tn}_{_ch['id']}_result.csv")
        for _tn, _ch, _src in _expected_filter_inputs
        if not os.path.isfile(os.path.join(_src, f"{_tn}_{_ch['id']}_result.csv"))
    ]
    if _missing_sources:
        preview = "\n  ".join(_missing_sources[:10])
        raise FileNotFoundError(
            "Stage 2.75 requires every expected source CSV before checkpointing; "
            f"missing {len(_missing_sources)} file(s):\n  {preview}"
        )

    # Pre-align: each exposure already went through the patch-fragment rule at Stage 2.25,
    # and aligned boxes no longer sit on their patch edges.
    _fragment_by_channel = {
        ch['id']: (resolve_patch_fragment(config, ch) if pipeline_mode != 'pre_align' else None)
        for ch in routing_config
    }

    _routing_by_id = {ch['id']: ch for ch in routing_config}

    def _fragment_paths(tile, channel):
        ids = [channel['id']] + ([channel['second_intensity_id']]
                                 if channel.get('double_exposure') else [])
        return fragment_candidate_paths(derived['pATH_DET_RES'], tile, ids)

    def _final_filter_signature(source, tile, ch_id):
        settings = {'stage': 'final_filter', 'channel': ch_id,
                    'params': _filter_params_by_channel[ch_id],
                    'filter_settings': _filter_signature}
        contrast_signature, _ = contrast_step(contrast_filter, derived['pATH_DET_RES'], tile, ch_id)
        if contrast_signature is not None:
            settings['contrast_filter'] = contrast_signature
        if _fragment_by_channel[ch_id] is not None:
            settings['patch_fragment'] = fragment_signature(
                _fragment_by_channel[ch_id], _fragment_paths(tile, _routing_by_id[ch_id]))
        return filter_input_signature(source, settings)

    def _filtered_checkpoint_ready(tile, channel, source_dir):
        ch_id = channel['id']
        target = os.path.join(_filter_dst, f"{tile}_{ch_id}_result.csv")
        rejected = os.path.join(_filter_dst, f"{tile}_{ch_id}_rejected.csv")
        source = os.path.join(source_dir, f"{tile}_{ch_id}_result.csv")
        manifest = os.path.join(_filter_dst, f"{tile}_{ch_id}_filter_manifest.json")
        signature = _final_filter_signature(source, tile, ch_id)
        return (os.path.isfile(target) and os.path.isfile(rejected)
                and output_manifest_valid(manifest, signature))

    _filter_done = all(
        _filtered_checkpoint_ready(_tn, _ch, _src)
        for _tn, _ch, _src in _expected_filter_inputs
    )
    if _filter_done:
        logging.info("Stage 2.75 checkpoint reached: all filtered tile CSVs exist.")
    else:
        logging.info("Stage 2.75: applying shared filter to tile CSVs...")
        _n_filtered_total = 0
        for _tn, _ch, _src in tqdm(_expected_filter_inputs, desc="Filter tiles"):
            _ch_id = _ch['id']
            _in_csv = os.path.join(_src, f"{_tn}_{_ch_id}_result.csv")
            _out_csv = os.path.join(_filter_dst, f"{_tn}_{_ch_id}_result.csv")
            _rejected_path = os.path.join(
                _filter_dst, f"{_tn}_{_ch_id}_rejected.csv")
            _manifest_path = os.path.join(
                _filter_dst, f"{_tn}_{_ch_id}_filter_manifest.json")
            _signature = _final_filter_signature(_in_csv, _tn, _ch_id)
            if _filtered_checkpoint_ready(_tn, _ch, _src):
                continue
            _params = _filter_params_by_channel[_ch_id]
            _input_df = provenance_columns(
                pd.read_csv(_in_csv), _tn, _ch_id)
            _filtered_df, _stats, _rejected_df = filter_detection_df(
                _input_df, _params, return_stats=True, return_rejected=True,
                context=f"{_in_csv} ({_ch_id})",
            )
            if _fragment_by_channel[_ch_id] is not None:
                _filtered_df, _rejected_df, _stats = suppress_patch_fragments(
                    _filtered_df, _rejected_df, _stats, _fragment_paths(_tn, _ch),
                    _fragment_by_channel[_ch_id])
            _, _snr_filter = contrast_step(contrast_filter, derived['pATH_DET_RES'], _tn, _ch_id)
            if _snr_filter is not None:
                _filtered_df, _rejected_df, _stats = _snr_filter(_filtered_df, _rejected_df, _stats)
            atomic_write_csv(_filtered_df, _out_csv)
            atomic_write_csv(_rejected_df, _rejected_path)
            write_output_manifest(
                _manifest_path, [_out_csv, _rejected_path], _signature)
            _n_filtered_total += _stats["removed_total"]
            logging.info(
                "[2.75][%s][%s] %s -> %s (removed=%s; score_min_removed=%s; params=%s)",
                _tn, _ch_id, _stats["before"], _stats["after"],
                _stats["removed_total"], _stats["removed"]["score_min"], _params,
            )
        logging.info("[2.75] filtered %s box(es).", _n_filtered_total)
        part = _filter_settings_file + ".part"
        with open(part, "w", encoding="utf-8") as handle:
            json.dump(_filter_signature, handle, indent=2)
        os.replace(part, _filter_settings_file)

    pATH_SRC_CSV = derived['channel_sources']

    stop_after(config, 'publish_filtered')

    # ==========================================
    # Stage 2.8: generate raw 2D histograms of intensity and area.
    # Input: _filter_src (raw CSV).
    # Output: 1_2d_raw/histograms/{tile}_{ch}_hist.png.
    # Delete the output directory to rebuild histograms without affecting later stages.
    # Controlled by detection_params.generate_histograms (default: true).
    # ==========================================
    _hist_dir = derived['pATH_HISTOGRAMS']
    if not dp.get('generate_histograms', True):
        logging.info("⏭️ [2.8] generate_histograms=false，跳过 raw 直方图生成。")
        _hist_todo = []
    else:
        _hist_todo = [
            (_tn, _ch)
            for _tn in _tile_names_all
            for _ch in routing_config
            if _ch.get('active', True)
            and os.path.exists(os.path.join(source_dir_for_channel(derived, pipeline_mode, _ch), f"{_tn}_{_ch['id']}_result.csv"))
            and not os.path.exists(os.path.join(_hist_dir, f"{_tn}_{_ch['id']}_hist.png"))
        ]
        if not _hist_todo:
            logging.info("✔️ Checkpoint 2.8 达成: raw 直方图已全部存在。")
    if _hist_todo:
        logging.info(f"阶段 2.8: 生成 {len(_hist_todo)} 个 raw 2D 直方图 ...")
        for _tn, _ch in tqdm(_hist_todo, desc="Raw histograms"):
            _ch_id    = _ch['id']
            _csv_path = os.path.join(source_dir_for_channel(derived, pipeline_mode, _ch), f"{_tn}_{_ch_id}_result.csv")
            _df_raw   = pd.read_csv(_csv_path)
            if _df_raw.empty:
                continue
            _areas = ((_df_raw['x2'] - _df_raw['x1']) * (_df_raw['y2'] - _df_raw['y1'])).values
            _means = _df_raw['mean'].values
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].hist(_means, bins=50, color='steelblue', edgecolor='none')
            axes[0].set_title(f'Intensity (mean)  |  {_tn} / {_ch_id}  |  n={len(_means):,}')
            axes[0].set_xlabel('mean pixel value')
            axes[0].set_ylabel('count')
            axes[1].hist(_areas, bins=50, color='salmon', edgecolor='none')
            axes[1].set_title(f'Area (px²)  |  {_tn} / {_ch_id}  |  n={len(_areas):,}')
            axes[1].set_xlabel('area (px²)')
            axes[1].set_ylabel('count')
            fig.tight_layout()
            fig.savefig(os.path.join(_hist_dir, f"{_tn}_{_ch_id}_hist.png"), dpi=100)
            plt.close(fig)
        logging.info(f"✔️ [2.8] 直方图输出至: {_hist_dir}")

    stop_after(config, 'histograms')

    # ==========================================
    # Tile-level stages do not need TeraStitcher XML.
    # Stage 2.9: optionally solve tile geometry and publish XMLs before Stage 3.
    # The stop point below leaves the generated XMLs ready for image merging.
    if solve_tile_positions:
        report_dir = derived['pATH_TILE_POSITIONS']
        solver_script = os.path.join(project_root, 'src', 'core', 'solve_tile_positions.py')
        xml_script = os.path.join(project_root, 'src', 'core', 'generate_merging_xml.py')
        frame_xml, recomputed = run_tile_position_stage(
            config, os.path.abspath(args.config), base_res_path,
            derived['pATH_DET_PREALIGN_FILTERED'], derived['pATH_ALIGN_OFFSETS'],
            report_dir, [os.path.basename(p) for p in pATHTILE_all],
            routing_config, solver_script, xml_script,
            solver_code=solver_code_sha256())
        paths['pATHXML'] = frame_xml
        logging.info("Stage 2.9 tile positions %s: %s",
                     "computed" if recomputed else "reused", frame_xml)

    stop_after(config, 'tile_positions')

    # Load TeraStitcher XML.
    # Use generated frame XML for tile-position solving; otherwise use configured paths.
    #
    # Explicit paths matter because stitching offsets may come from a reference channel
    # whose XML is absent from detection folders or replaced by an old zero-offset XML.
    # Cell coordinates must use the XML that merged the registered whole-brain image.
    tile_size = dp.get('tILESIZE', 2048)
    xml_candidates = []
    if paths.get('pATHXML'):
        xml_candidates.append(paths['pATHXML'])
    if not solve_tile_positions:
        xml_candidates += [os.path.join(anchor_dir, n) for n in ('xml_merging.xml', 'xml_import.xml')]
    if paths.get('pATHXML') and not os.path.isfile(paths['pATHXML']):
        raise FileNotFoundError(
            f"Explicit paths.pATHXML does not exist: {paths['pATHXML']}")
    pATHxml = next((p for p in xml_candidates if os.path.isfile(p)), None)

    if pATHxml:
        if align_settings is not None:
            validate_stitching_xml_frame(pATHxml, align_settings['stitching_reference_channel'])
        dir_dict, H, W, Z, z_start, disp_mat_fin = loadTeraxml(pATHxml, tile_size)
        _absd = disp_mat_fin[:, :, 2]
        _dmin, _dmax = _absd.min(), _absd.max()
        logging.info(f"✔️ 已加载 TeraStitcher XML: {pATHxml}")
        logging.info(f"  画布 W×H = {W}×{H}, Z = {Z}, z_start = {z_start}, "
                     f"ABS_D 范围 = [{_dmin}, {_dmax}]")
        if _dmin == _dmax:
            logging.warning(
                f"⚠️ 这份 XML 的 ABS_D 全部等于 {_dmin}，即没有任何 z 方向拼接位移，"
                f"于是 Z = stack_slices、每个 tile 的 z0 都是 0。若注册用的全脑图像是用带 z 位移的 "
                f"XML merge 出来的，细胞 z 会逐 tile 错位（错位量 = ABS_D − max(ABS_D)）。"
                f"请确认这份 XML 就是 merge 出那张图的同一份。"
            )
    elif dp.get('allow_grid_fallback', False):
        # Fall back to grid offsets inferred from tile directory names.
        # Uniform spacing lacks tile-specific TeraStitcher offsets and may introduce
        # errors of tens of pixels per step, accumulating to hundreds across the grid.
        overlap_pct = pre_align_cfg.get('tile_overlap_pct', 15)
        logging.warning("⚠️ 未找到任何 TeraStitcher XML，allow_grid_fallback=true，"
                        "回退到文件名解析的【均匀网格】全局偏移。")
        logging.warning("   这套坐标不等于真实拼接坐标，不要用它做配准/图谱定量。已尝试的路径：")
        for _p in xml_candidates:
            logging.warning(f"     - {_p}")
        dir_dict, disp_mat_fin = compute_grid_fallback_offsets(
            pATHTILE_all, tile_size, overlap_pct, xy_res_um=dp.get('xy_resolution_um', 0.65)
        )
        logging.info(f"  解析到 {len(dir_dict)} 个 tile，网格 {disp_mat_fin.shape[0]}×{disp_mat_fin.shape[1]}")
        H = disp_mat_fin[:, :, 1].max() + tile_size
        W = disp_mat_fin[:, :, 0].max() + tile_size
        Z = len(os.listdir(pATHTILE_all[0])) if pATHTILE_all else 1
        z_start = 0
    else:
        raise FileNotFoundError(
            "❌ 找不到 TeraStitcher 拼接坐标文件，已尝试：\n"
            + "\n".join(f"    - {p}" for p in xml_candidates)
            + "\n  请在 config 的 paths 里加 \"pATHXML\" 指向 merge 出注册用图像的那份 "
              "xml_merging.xml，或确认 anchor 通道目录下存在该文件。\n"
              "  （若确实要用文件名推算的均匀网格跑，设 detection_params.allow_grid_fallback=true，"
              "但那套坐标不能用于配准。）"
        )

    # ==========================================
    # Stage 3: global stitching, Z-Link, and colocalization with checkpoints.
    # ==========================================
    # Image stitching uses the per-channel XMLs produced above. It is separate
    # from Stage 3, which stitches cell coordinates rather than raw pixels.
    if config.get('direct_stitching', {}).get('enabled', False):
        from src.core.stitch_raw_tiles import run as run_direct_stitching
        logging.info("Direct image stitching enabled; stitching raw channels before Stage 3.")
        run_direct_stitching(Path(args.config), skip_completed=True)
    stop_after(config, 'image_stitching')

    routing_config = [ch for ch in config.get('channels_routing', []) if ch.get('active', True)]
    num_tiles = len(pATHTILE_all)
    BOX_COLS  = ["x1", "y1", "x2", "y2", "score", "mean", "class", "z"]

    # Run global 2D stitching and Z-Link independently for each channel.
    # Existing checkpoints: 5_2d_global/<ch>_2d_global.csv and 6_3d_global/<ch>_3d_tracked.pkl.
    zl      = config.get('z_linker', {})
    zl_soma = zl.get('soma', {})
    zl_tf   = zl.get('tf', {})
    zl_params = stage3_link_params(zl)   # defaults: z_linker.STAGE3_LINK_DEFAULTS
    geom = {'dir_dict': dir_dict, 'disp_mat_fin': disp_mat_fin, 'z_start': z_start, 'Z': Z,
            'H': H, 'W': W, 'tile_size': tile_size, 'num_tiles': num_tiles,
            'xml_source': pATHxml}
    # Stage 2.97: measure per-seam, per-z-segment residual offsets for Stage 3 dedup.
    seam_enabled, seam_params = resolve_seam_params(config)
    if seam_enabled and num_tiles > 1:
        _active_ids = [ch['id'] for ch in routing_config]
        _seam_frame = config.get('stitching_reference_channel')
        geom['seam_offsets_csv'] = run_seam_offset_stage(
            routing_config,
            {cid: pATH_SRC_CSV[cid] if isinstance(pATH_SRC_CSV, dict) else pATH_SRC_CSV
             for cid in _active_ids},
            geom, os.path.join(derived['pATH_GLOBAL_2D'], 'seam_offsets'),
            _seam_frame if _seam_frame in _active_ids else None, seam_params,
            stage3_worker_count(config, len(routing_config)))
        geom['seam_seg_layers'] = seam_params['seg_layers']
    stop_after(config, 'seam_offsets')
    ch_results = run_stage3_channel_pool(
        routing_config, stage3_worker_count(config, len(routing_config)),
        pATH_SRC_CSV, derived['pATH_GLOBAL_2D'], derived['pATH_CHANNEL_3D'], geom, zl_params,
        base_res_path)

    # Seam deduplication QC (read-only): residual cross-tile duplicates + a few review PNGs.
    from src.qc.run_qc import run_stitch_dedup_stage
    run_stitch_dedup_stage(config, base_res_path, geom, routing_config,
                           {ch['id']: pATH_SRC_CSV[ch['id']] if isinstance(pATH_SRC_CSV, dict) else pATH_SRC_CSV
                            for ch in routing_config},
                           derived, stage3_worker_count(config, len(routing_config)))
    # Seam consistency of the Stage 2.9 positions + images of the worst dedup seams (read-only).
    from src.qc.run_qc import run_seam_checks
    run_seam_checks(config, base_res_path, geom, routing_config,
                    {ch['id']: pATH_SRC_CSV[ch['id']] if isinstance(pATH_SRC_CSV, dict) else pATH_SRC_CSV
                     for ch in routing_config}, derived)

    stop_after(config, 'z_linking')

    bbox_path = os.path.join(derived['pATH_COLOCALIZATION'], "coloc_result.csv")
    source_3d_path = os.path.join(
        derived['pATH_COLOCALIZATION'], 'coloc_source_3d.csv')
    source_boxes_path = os.path.join(
        derived['pATH_COLOCALIZATION'], 'coloc_source_boxes.csv')
    manifest_path = os.path.join(
        derived['pATH_COLOCALIZATION'], '_provenance_manifest.json')
    final_results = None
    source_checkpoint_ready = (output_manifest_valid(
        manifest_path, stage4_input_signature(derived, routing_config, config, pATHxml)))
    if source_checkpoint_ready:
        columns = set(pd.read_csv(bbox_path, nrows=0).columns)
        source_checkpoint_ready = {
            'coloc_id', 'source_3d', 'source_trace_status',
            'cx', 'cy', 'cz', 'x1_3d', 'y1_3d', 'x2_3d', 'y2_3d',
            'z_min', 'z_max', 'bounds_method', 'soma_status', 'tf_status'
        } <= columns
    if os.path.isfile(bbox_path) and not source_checkpoint_ready:
        logging.info("Stage 4 provenance checkpoint incomplete or stale; rebuilding.")

    if source_checkpoint_ready:
        logging.info(f"✔️ Checkpoint 2 达成: 加载已有的全局检测结果 {bbox_path}")
        df_boxes = pd.read_csv(bbox_path)
        final_results = df_boxes[["x1", "y1", "x2", "y2", "score", "mean", "class", "z"]].values
        if final_results.ndim == 1:
            final_results = final_results.reshape(1, -1)
    else:
        logging.info("阶段 3: 开始合并 Tile 并运行 Z-Linker (先独立 3D 追踪，再 3D 共定位)...")

        soma_ch_ids = [ch['id'] for ch in routing_config
                       if ch.get('type', 'soma') == 'soma' and ch.get('active', True)]
        tf_ch_ids   = [ch['id'] for ch in routing_config
                       if ch.get('type', 'tf')   == 'tf'   and ch.get('active', True)]

        soma_vol_by_ch = {}   # ch_id → volumetric_list (for 3D coloc)
        tf_vol_by_ch   = {}
        for cid in soma_ch_ids + tf_ch_ids:
            pkl_path = os.path.join(derived['pATH_CHANNEL_3D'], f"{cid}_3d_tracked.pkl")
            if os.path.exists(pkl_path):   # Skip channels without detections and a pickle.
                with open(pkl_path, 'rb') as pf:
                    (soma_vol_by_ch if cid in soma_ch_ids else tf_vol_by_ch)[cid] = pickle.load(pf)

        # Keep a snapshot of each channel track before class labels are merged.
        for cid, volumes in soma_vol_by_ch.items():
            for cell in volumes:
                cell['source_tracks'] = [(cid, cell.copy())]

        # ====== 3. 3D Colocalization ======
        # Phase A: match soma volumes by 3D IoU and merge them into the main list.
        iou_thresh_3d   = zl_soma.get('iou_thresh_3d', 0.15)
        iomin_thresh_3d = zl_soma.get('iomin_thresh_3d', 0.5)
        z_pad_3d        = zl_soma.get('z_pad_3d', 2)
        cross_iou       = zl_soma.get('cross_class_iou_thresh', 0.5)
        # A small neuron box inside a large glia box has low IoU; drop it by containment.
        cross_contain   = zl_soma.get('cross_class_contain_thresh', 0.8)
        decision_rows = []
        # Same-channel neuron/glia duplicates first: once a neuron track merges with
        # another channel, the dedup after Phase A can no longer see the pair.
        suppress_cross_class_per_channel(
            soma_vol_by_ch, soma_ch_ids, iou_thresh=cross_iou, z_pad=z_pad_3d,
            decision_rows=decision_rows, contain_thresh=cross_contain)

        merged_soma_vols = list(soma_vol_by_ch.get(soma_ch_ids[0], [])) if soma_ch_ids else []
        for cid_b in soma_ch_ids[1:]:
            cells_b = soma_vol_by_ch.get(cid_b, [])
            matched_pairs, unmatched_a, unmatched_b = match_soma_3d_iou(
                merged_soma_vols, cells_b,
                iou_thresh=iou_thresh_3d, iomin_thresh=iomin_thresh_3d, z_pad=z_pad_3d
            )
            for a_cell, b_cell in matched_pairs:
                iou, iomin = soma_match_metrics(a_cell, b_cell, z_pad_3d)
                a_cell.setdefault('match_evidence', []).append({
                    'match_type': 'soma_iou',
                    'channel': cid_b,
                    'track_id': b_cell.get('track_id', ''),
                    'iou': iou, 'iomin': iomin,
                    'iou_threshold': iou_thresh_3d,
                    'iomin_threshold': iomin_thresh_3d,
                    'z_pad': z_pad_3d,
                })
                merge_soma_volumes_union(a_cell, b_cell)
                a_cell['source_tracks'].extend(b_cell['source_tracks'])
                a_cell['class'] = _merge_class(a_cell['class'], b_cell['class'])
            merged_soma_vols = merged_soma_vols + unmatched_b
        filtered_tf_objects = set()
        merged_soma_vols = suppress_cross_class_overlap(
            merged_soma_vols, iou_thresh=cross_iou, z_pad=z_pad_3d,
            decision_rows=decision_rows, contain_thresh=cross_contain
        )
        n_multi  = sum(1 for c in merged_soma_vols if len(class_markers(c['class'])) > 1)
        n_single = len(merged_soma_vols) - n_multi
        logging.info(f"✔️ [3A] Soma 3D IoU 匹配: {len(merged_soma_vols)} 个 "
                     f"(多阳性 {n_multi}, 单阳性 {n_single})")

        # Phase B: annotate soma with TF boxes fully contained by soma boxes.
        xy_margin          = zl_tf.get('containment_xy_margin', 0)
        max_center_dist    = zl_tf.get('max_center_dist_ratio', 0.5)
        # 'all': a merged soma takes a TF only if the TF passes containment against the
        # original box of every soma channel in it; 'union': gate on the merged union box.
        soma_channel_rule  = zl_tf.get('soma_channel_rule', 'all')
        if soma_channel_rule not in ('all', 'union'):
            raise ValueError(f"z_linker.tf.soma_channel_rule must be 'all' or 'union', "
                             f"got {soma_channel_rule!r}")
        tf_gate_channels   = set(soma_ch_ids) if soma_channel_rule == 'all' else None
        tf_bbox_max_w = zl_tf.get('bbox_max_w', None)
        tf_bbox_max_h = zl_tf.get('bbox_max_h', None)
        # TF tracks of different channels on one nucleus (same layer, 2D IoMin >= this,
        # one-to-one) pass the z test together; null = each TF on its own midpoint.
        nucleus_iomin = zl_tf.get('nucleus_iomin', 0.7)
        tf_kept_by_ch = {}
        for cid in tf_ch_ids:
            tf_vols = tf_vol_by_ch.get(cid, [])
            if (tf_bbox_max_w is not None or tf_bbox_max_h is not None) and tf_vols:
                n_before = len(tf_vols)
                old_tf_vols = tf_vols
                tf_vols = [
                    v for v in tf_vols
                    if (tf_bbox_max_w is None or v['x2_3d'] - v['x1_3d'] <= tf_bbox_max_w)
                    and (tf_bbox_max_h is None or v['y2_3d'] - v['y1_3d'] <= tf_bbox_max_h)
                ]
                accepted_objects = {id(v) for v in tf_vols}
                for rejected_tf in old_tf_vols:
                    if id(rejected_tf) not in accepted_objects:
                        filtered_tf_objects.add(id(rejected_tf))
                        decision_rows.append({
                            'stage': 'tf_size_filter', 'channel': cid,
                            'track_id': rejected_tf.get('track_id', ''),
                            'other_track_id': '', 'decision': 'rejected_tf',
                            'reason': 'bbox_max_size', 'metric': '',
                            'threshold': f"{tf_bbox_max_w},{tf_bbox_max_h}",
                        })
                logging.info(f"  [{cid}] TF size filter: {n_before} → {len(tf_vols)} "
                             f"(bbox_max_w={tf_bbox_max_w}, bbox_max_h={tf_bbox_max_h})")
            tf_kept_by_ch[cid] = tf_vols
        nucleus_z = {}
        if nucleus_iomin is not None:
            nucleus_list, nucleus_pairs = tf_nucleus_groups(tf_kept_by_ch, nucleus_iomin)
            nucleus_z = tf_nucleus_z_ranges(tf_kept_by_ch, nucleus_list)
            decision_rows.extend({
                'stage': 'tf_nucleus', 'channel': ch_a,
                'track_id': tf_kept_by_ch[ch_a][i].get('track_id', ''),
                'other_track_id': tf_kept_by_ch[ch_b][j].get('track_id', ''),
                'decision': 'same_nucleus', 'reason': f'paired_with_{ch_b}',
                'metric': iomin, 'threshold': nucleus_iomin,
            } for ch_a, i, ch_b, j, iomin in nucleus_pairs)
            logging.info(f"✔️ [3B] TF 同一细胞核: {len(nucleus_list)} 组（z 判定共用）")
        for cid in tf_ch_ids:
            tf_vols = tf_kept_by_ch[cid]
            if tf_vols and merged_soma_vols:
                merged_soma_vols = annotate_soma_with_tf_containment(
                    merged_soma_vols, tf_vols, xy_margin=xy_margin,
                    max_center_dist_ratio=max_center_dist, source_channel=cid,
                    soma_channels=tf_gate_channels,
                    tf_z_ranges=[nucleus_z.get((cid, i)) for i in range(len(tf_vols))],
                )
                logging.info(f"✔️ [3B] [{cid}] TF containment 标注完成")
        if zl_tf.get('nucleus_unit_match', False) and nucleus_iomin is not None and merged_soma_vols:
            n_moved = unify_nucleus_matches(merged_soma_vols, nucleus_list, tf_kept_by_ch, tf_ch_ids)
            logging.info(f"[3B] Nucleus-unit matching: {n_moved} TF tracks moved or added so that "
                         "each Sox9/Olig2 nucleus sits on one soma")
        matched_tf_objects = {
            id(source) for soma in merged_soma_vols
            for channel, source in soma.get('source_tracks', ())
            if channel in tf_ch_ids
        }
        tf_markers_set = {channel_marker(cid) for cid in tf_ch_ids}
        n_tf_annotated = sum(
            1 for c in merged_soma_vols
            if tf_markers_set & set(class_markers(c['class']))
        )
        logging.info(f"✔️ [3B] 全部TF标注完成: {n_tf_annotated} 个 soma 有 TF marker")

        # Normalize class labels to remove pseudo markers from old channel names.
        # Merged cells already pass through _merge_class; normalize single-channel cells here.
        for soma in merged_soma_vols:
            _base, _mk = split_class(soma['class'])
            soma['class'] = f"{_base}_" + "_".join(sorted(_mk)) if _mk else _base

        # Phase C: output center-z 2D boxes and exclude TF-only detections.
        output_rows = []
        for soma in merged_soma_vols:
            bbox, center_z = coloc_display_box(soma)
            output_rows.append([
                bbox[0], bbox[1], bbox[2], bbox[3],
                soma['score'], soma['mean'], soma['class'], center_z
            ])

        soma_3d = (np.array(output_rows, dtype=object)
                   if output_rows else np.empty((0, 8), dtype=object))

        xy_um = float(dp.get('xy_resolution_um', 0.65))
        z_um = float(dp.get('z_resolution_um', 8.0))
        out_coloc = os.path.join(derived['pATH_COLOCALIZATION'], 'coloc_result.csv')
        write_source_boxes(source_boxes_path, merged_soma_vols)
        write_source_3d(source_3d_path, merged_soma_vols, xy_um, z_um)
        write_match_evidence(
            os.path.join(derived['pATH_COLOCALIZATION'], 'coloc_match_evidence.csv'),
            merged_soma_vols)
        decisions_path = os.path.join(
            derived['pATH_COLOCALIZATION'], 'coloc_decisions.csv')
        with open(decisions_path + '.part', 'w', newline='', encoding='utf-8') as handle:
            columns = ['stage', 'channel', 'track_id', 'other_track_id',
                       'decision', 'reason', 'metric', 'threshold']
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(decision_rows)
            for cid in tf_ch_ids:
                for tf_track in tf_vol_by_ch.get(cid, []):
                    if (id(tf_track) not in matched_tf_objects
                            and id(tf_track) not in filtered_tf_objects):
                        writer.writerow({
                            'stage': 'tf_containment', 'channel': cid,
                            'track_id': tf_track.get('track_id', ''),
                            'other_track_id': '', 'decision': 'unmatched_tf',
                            'reason': 'no_accepted_soma', 'metric': '',
                            'threshold': max_center_dist,
                        })
        os.replace(decisions_path + '.part', decisions_path)
        logging.info(f"✔️ [3C] 共定位结果: {len(soma_3d)} 个细胞 → {out_coloc}")

        final_results = soma_3d

        # Save the global 3D report.
        if final_results is not None and len(final_results) > 0:
            df = pd.DataFrame(final_results, columns=BOX_COLS)
            df['coloc_id'] = [cell_id(soma, index)
                              for index, soma in enumerate(merged_soma_vols)]
            df['source_3d'] = [source_3d_json(soma, xy_um, z_um)
                               for soma in merged_soma_vols]
            for field in ('cx', 'cy', 'cz', 'x1_3d', 'y1_3d',
                          'x2_3d', 'y2_3d', 'z_min', 'z_max',
                          'bounds_method'):
                df[field] = [soma.get(field) for soma in merged_soma_vols]
            status_rows = [colocalization_status(soma, soma_ch_ids, tf_ch_ids)
                           for soma in merged_soma_vols]
            for field in ('soma_positive_channels', 'soma_positive_count',
                          'soma_status', 'tf_positive_channels',
                          'tf_positive_count', 'tf_status'):
                df[field] = [row[field] for row in status_rows]
            df['cx_um'] = [float(soma['cx']) * xy_um for soma in merged_soma_vols]
            df['cy_um'] = [float(soma['cy']) * xy_um for soma in merged_soma_vols]
            df['cz_um'] = [(float(soma['cz']) - 1) * z_um
                           for soma in merged_soma_vols]
            df['xy_um_per_px'] = xy_um
            df['z_um_per_slice'] = z_um

            traces = [primary_source_trace(soma) for soma in merged_soma_vols]
            df['tile_name'] = [trace[0] for trace in traces]
            df['slice_name'] = [trace[1] for trace in traces]
            df['source_trace_status'] = [trace[2] for trace in traces]

            # Save the full checkpoint CSV for later stages.
            df.to_csv(bbox_path + '.part', index=False)
            os.replace(bbox_path + '.part', bbox_path)
            logging.info(f"✔️ 已输出 目标4 checkpoint: {bbox_path}")

            # Save one CSV per cell type.
            class_paths = []
            for cls, cls_df in df.groupby('class'):
                safe_cls = str(cls).replace('/', '_').replace('\\', '_')
                class_path = os.path.join(
                    derived['pATH_COLOCALIZATION'], f"{safe_cls}.csv")
                cls_df.to_csv(class_path + '.part', index=False)
                os.replace(class_path + '.part', class_path)
                class_paths.append(class_path)
            logging.info(f"✔️ 已输出 目标4 ({df['class'].nunique()} 种细胞类型) → {derived['pATH_COLOCALIZATION']}")
        else:
            class_paths = []
            pd.DataFrame(columns=[*BOX_COLS, 'coloc_id', 'source_3d',
                                  'cx', 'cy', 'cz', 'x1_3d', 'y1_3d',
                                  'x2_3d', 'y2_3d', 'z_min', 'z_max',
                                  'bounds_method',
                                  'soma_positive_channels', 'soma_positive_count',
                                  'soma_status', 'tf_positive_channels',
                                  'tf_positive_count', 'tf_status',
                                  'tile_name', 'slice_name',
                                  'source_trace_status', 'cx_um', 'cy_um', 'cz_um',
                                  'xy_um_per_px', 'z_um_per_slice']).to_csv(
                out_coloc + '.part', index=False)
            os.replace(out_coloc + '.part', out_coloc)
            logging.warning("⚠️ 全局未检测到任何 3D 目标。")

        write_output_manifest(
            manifest_path,
            [bbox_path, source_3d_path, source_boxes_path,
             os.path.join(derived['pATH_COLOCALIZATION'],
                          'coloc_match_evidence.csv'),
             decisions_path, *class_paths],
            stage4_input_signature(derived, routing_config, config, pATHxml))

    stop_after(config, 'colocalization')

    # ==========================================
    # Stage 4: generate analysis statistics and centroids.
    # ==========================================
    report_path = os.path.join(derived['pATH_COLOCALIZATION'], "global_summary_statistics.csv")

    export_manifest = os.path.join(derived['pATH_COLOCALIZATION'], '_exports_manifest.json')
    export_signature = {
        'colocalization': file_stamp(bbox_path, with_hash=True),
        'generate_analysis_report': config.get('generate_analysis_report', False),
        'export_version': 1,
    }
    if output_manifest_valid(export_manifest, export_signature):
        stop_after(config, 'exports')
        logging.info('Exports complete; all pipeline checkpoints reused successfully.')
        sys.exit(0)
    export_paths = []

    if final_results is not None and len(final_results) > 0:
        df_final = pd.read_csv(bbox_path)
        total_cells = len(df_final)

        # Split class labels into base types and marker names.
        # split_class also drops pseudo markers from old names such as GFP_3.
        parsed_cls = df_final['class'].apply(split_class)
        df_final['base_type']   = parsed_cls.apply(lambda pc: pc[0])
        df_final['marker_set']  = parsed_cls.apply(lambda pc: frozenset(pc[1]))
        df_final['class_clean'] = parsed_cls.apply(
            lambda pc: f"{pc[0]}_" + "_".join(sorted(pc[1])) if pc[1] else pc[0]
        )

        # Count marker combinations.
        combo_counts = df_final['class_clean'].value_counts()

        # Count base cell types.
        base_counts = df_final['base_type'].value_counts()

        # Collect markers and calculate positivity independently.
        all_markers_found = set()
        for ms in df_final['marker_set']:
            all_markers_found.update(ms)

        marker_counts = {}
        for m in sorted(all_markers_found):
            # Match exact marker tokens to avoid substring matches.
            marker_counts[m] = int(df_final['marker_set'].apply(lambda s: m in s).sum())

        # Write the detailed analysis report.
        if config.get('generate_analysis_report', False):
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("=== Base Cell Type (基础细胞类型) ===\n")
                f.write("Type,Count,Percentage(%)\n")
                for t, count in base_counts.items():
                    f.write(f"{t},{count},{count / total_cells * 100:.2f}%\n")
            
                f.write("\n=== Subtypes & Colocalization (具体组合) ===\n")
                f.write("Subtype,Count,Percentage(%)\n")
                for sub, count in combo_counts.items():
                    f.write(f"{sub},{count},{count / total_cells * 100:.2f}%\n")
                
                f.write("\n=== Single Marker Positivity (各标记物全局阳性率) ===\n")
                f.write("Marker,Count,Percentage(%)\n")
                for m, count in marker_counts.items():
                    f.write(f"{m},{count},{count / total_cells * 100:.2f}%\n")

        # Calculate centroids for each final class.
        df_final['cx'] = (df_final['x1'] + df_final['x2']) / 2
        df_final['cy'] = (df_final['y1'] + df_final['y2']) / 2
        df_final['cx_um'] = df_final['cx'] * df_final['xy_um_per_px']
        df_final['cy_um'] = df_final['cy'] * df_final['xy_um_per_px']
        df_final['cz_um'] = (df_final['z'] - 1) * df_final['z_um_per_slice']
        
        for label, group in df_final.groupby('class_clean'):
            group_sorted = group.sort_values('z')
            out_df = group_sorted[['cx', 'cy', 'z', 'cx_um', 'cy_um', 'cz_um',
                                   'score', 'slice_name', 'tile_name',
                                   'coloc_id', 'source_trace_status']]
            
            # Sanitize labels for output filenames.
            safe_label = str(label).replace('/', '_').replace('\\', '_')
            save_path = os.path.join(derived['pATH_CENTROIDS'], f"ob_{safe_label}.csv")
            atomic_write_csv(out_df, save_path)
            export_paths.append(save_path)
            
        logging.info(f"已生成所有 {len(combo_counts)} 种子类型的质心文件，保存在: {derived['pATH_CENTROIDS']}")
        if config.get('generate_analysis_report', False):
            export_paths.append(report_path)
        write_output_manifest(export_manifest, export_paths, export_signature)
        logging.info("Stage 4 complete: cell centroids written.")

    stop_after(config, 'exports')

    # Distribution QC, optional integrity QC and the summary qc/qc_summary.json + qc/index.html.
    from src.qc.run_qc import run_final_checks
    run_final_checks(config, base_res_path,
                     {ch['id']: pATH_SRC_CSV[ch['id']] if isinstance(pATH_SRC_CSV, dict) else pATH_SRC_CSV
                      for ch in routing_config})

    logging.info(f"🎉 动态多通道推断全部完成！总耗时: {(time.time() - start_time)/60:.2f} 分钟。")

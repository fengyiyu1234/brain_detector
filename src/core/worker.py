import sys
sys.path.insert(0, '../')
import cv2
import os
cv2.setNumThreads(0)
os.environ["OMP_NUM_THREADS"] = "1"
import csv
import json
import numpy as np
from ultralytics import YOLO
import logging
from tqdm import tqdm
from .stitcher import stitchDetection
from .patch_grid import padded_size, patch_origins
from src.utils.image import normalize_for_detection
from src.core.provenance import stable_id, file_stamp, file_sha256, atomic_json
from concurrent.futures import ThreadPoolExecutor
import logging
import torch
from src.utils.logger import setup_logging
from src.utils.io import listTile, resolve_tile_dir, anchor_slice_key

logger = logging.getLogger(__name__)

_global_models = {}
_worker_device = 'cpu'

def init_worker(config, gpu_id=None):
    """加载模型到当前进程（每个 tile 进程启动时调用一次）。"""
    global _global_models, _worker_device
    if gpu_id is not None and torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        _worker_device = f'cuda:{gpu_id}'
    else:
        _worker_device = config['device']
    device = _worker_device
    routing_config = config.get('channels_routing_detect') or [
        ch for ch in config.get('channels_routing', []) if ch.get('active', True)
    ]
    required_models = {ch['model'].lower() for ch in routing_config}

    if 'yolo' in required_models:
        try:
            _project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            yolo_path = config['models']['yolo_path']
            if not os.path.isabs(yolo_path):
                yolo_path = os.path.join(_project_root, yolo_path)
            _global_models['yolo'] = YOLO(yolo_path, task='detect')
            _global_models['yolo'].model.to(device)  # 提前占 GPU 显存，防止 TF 后来挤占
            _global_models['yolo_classes'] = config.get('model_classes', {}).get('yolo', {"0": "neuron", "1": "glia"})
            print(f"[Worker PID:{os.getpid()}] ✔️ YOLO 模型加载成功")
        except Exception as e:
            print(f"[Worker PID:{os.getpid()}] ❌ YOLO 加载失败: {e}")


    if 'stardist' in required_models:
        try:
            import tensorflow as tf
            tf_gpus = tf.config.list_physical_devices('GPU')
            if tf_gpus:
                gpu_idx = int(_worker_device.split(':')[-1]) if ':' in _worker_device else 0
                # 多卡时 TF 放另一块 GPU 避免与 PyTorch 争显存；单卡共用同一块
                if len(tf_gpus) > 1:
                    tf_gpu_idx = (gpu_idx + 1) % len(tf_gpus)
                else:
                    tf_gpu_idx = 0
                target_gpu = tf_gpus[tf_gpu_idx]
                tf.config.set_visible_devices(target_gpu, 'GPU')
                tf.config.experimental.set_memory_growth(target_gpu, True)
            from stardist.models import StarDist2D
            _project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            sd_basedir = config.get('models', {}).get('stardist_basedir', None)
            sd_name    = config.get('models', {}).get('stardist_name', '2D_versatile_fluo')
            if sd_basedir:
                if not os.path.isabs(sd_basedir):
                    sd_basedir = os.path.join(_project_root, sd_basedir)
                _global_models['stardist'] = StarDist2D(None, name=sd_name, basedir=sd_basedir)
            else:
                _global_models['stardist'] = StarDist2D.from_pretrained('2D_versatile_fluo')
            print(f"[Worker PID:{os.getpid()}] ✔️ StarDist 模型加载成功")
        except Exception as e:
            print(f"[Worker PID:{os.getpid()}] ❌ StarDist 加载失败: {e}")
            raise RuntimeError(f"StarDist model failed to load: {e}") from e

def fast_cloud_read(local_path):
    # 没有任何乱七八糟的拷贝，纯粹的极速直读
    return cv2.imread(local_path, cv2.IMREAD_ANYDEPTH)

def calculate_ioa(box_nuc, box_soma):
    """计算细胞核在胞体内的占比 (Intersection over Area of Nucleus)"""
    xA = max(box_nuc[0], box_soma[0])
    yA = max(box_nuc[1], box_soma[1])
    xB = min(box_nuc[2], box_soma[2])
    yB = min(box_nuc[3], box_soma[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    nucArea = (box_nuc[2] - box_nuc[0]) * (box_nuc[3] - box_nuc[1])
    return interArea / float(nucArea)




def stardist_regions_with_scores(labels, details, image):
    """Pair rendered StarDist labels with their original instance probabilities.

    StarDist renders instance i with label i+1, even when an overlapping
    instance has no remaining pixels in the label image.
    """
    from skimage.measure import regionprops

    probabilities = np.asarray(details['prob'])
    for region in regionprops(labels, intensity_image=image):
        index = region.label - 1
        if index >= len(probabilities):
            raise ValueError(f"StarDist label {region.label} has no instance probability")
        yield region, float(probabilities[index])

def tile_progress(pATHTEST, anchor_root):
    """Return '（k/N）' for this tile within the anchor channel's full tile list."""
    try:
        tiles = [os.path.abspath(p) for p in listTile(anchor_root)[1]]
        return f"（{tiles.index(os.path.abspath(pATHTEST)) + 1}/{len(tiles)}）"
    except (OSError, ValueError):
        return ""


def process_single_tile(i, pATHTEST, config):
    current_logger = logging.getLogger(__name__)
    dir_name = os.path.basename(pATHTEST)

    dp = config['detection_params']
    derived = config['derived_paths']
    paths = config['paths']
    device = _worker_device

    output_dir = derived.get('pATH_DET_RES')
    if output_dir:
        setup_logging(log_path=output_dir)

    current_logger = logging.getLogger(__name__)
    current_logger.info(f"🚀 Worker (PID:{os.getpid()}) 开始接管 Tile: {dir_name}，日志已绑定至输出目录！")

    # --- 1. 解析路由 (含 double_exposure 展开出的第二曝光合成通道，仅用于检测) ---
    routing_config = config.get('channels_routing_detect') or [
        ch for ch in config.get('channels_routing', []) if ch.get('active', True)
    ]

    if not routing_config:
        current_logger.error("配置文件中没有激活的 channels_routing！")
        return [], dir_name

    # --- 2. Checkpoint (按通道精细跳过) ---
    channels_to_run = [
        ch for ch in routing_config
        if not os.path.exists(
            os.path.join(derived['pATH_DET_RES'], f"{dir_name}_{ch['id']}_result.csv")
        )
    ]
    skipped = [ch['id'] for ch in routing_config if ch not in channels_to_run]
    if skipped:
        print(f"[{dir_name}] 已有结果，跳过通道: {skipped}")
    if not channels_to_run:
        print(f"[{dir_name}] 所有通道均已完成，跳过该 Tile。")
        return [], dir_name

    # --- 3. 打印确认通道路由 (模型已在 init_worker 中加载) ---
    progress = tile_progress(pATHTEST, paths[routing_config[0]['dir_key']])
    print(f"\n[{dir_name}]{progress} === 确认通道推理路由 ===")
    for ch in channels_to_run:
        ch_dir = paths.get(ch['dir_key'], 'Unknown')
        print(f" -> 通道: {ch['id']} ({ch.get('type', 'N/A')}) | 模型: {ch['model'].upper()} | 路径: {ch_dir}")
    print("================================\n")

    yolo_classes = _global_models.get('yolo_classes', config.get('model_classes', {}).get('yolo', {"0": "neuron", "1": "glia"}))

    # --- 4. 建立多通道文件索引 (完美镜像结构版) ---
    anchor_ch = routing_config[0]
    anchor_root = os.path.abspath(paths[anchor_ch['dir_key']])

    print(f"\n[{dir_name}] ====== 文件检索 Checkpoint ======")

    # 获取锚点通道的所有图片
    testnames = []
    if os.path.exists(pATHTEST):
        for f in os.listdir(pATHTEST):
            if f.lower().endswith(('.tif', '.tiff')) and not f.startswith('.'):
                testnames.append(f)
        testnames.sort()

    print(f" -> 锚点通道 [{anchor_ch['id']}] (路径: {pATHTEST})")
    print(f"    共找到切片: {len(testnames)} 张")

    if not testnames:
        current_logger.error(f"❌ 严重错误: 目录中没找到任何 tif/tiff，跳过此 Tile！")
        return [], dir_name

    # 提取无后缀名作为 Key
    testnames_no_ext = [os.path.splitext(f)[0] for f in testnames]

    is_downsample = dp.get('DOWNSAMPLE', False)

    if is_downsample:
        z_step = dp.get('DOWNSAMPLE_Z_STEP', 2)
        if z_step <= 1:
            current_logger.warning("⚠️ 开启了 DOWNSAMPLE 但 DOWNSAMPLE_Z_STEP <= 1，已自动修正为步长 2")
            z_step = 2

        current_logger.info(f"🚀 跳层检测开启：每隔 {z_step-1} 张处理一张 (抽样步长={z_step})")
        testnames = testnames[::z_step]
        testnames_no_ext = testnames_no_ext[::z_step]
    else:
        z_step = 1

    # 获取相对的二级结构路径
    rel_tile_path = os.path.relpath(pATHTEST, anchor_root)
    channel_files_indices = {}

    # 精准映射镜像通道
    for ch in channels_to_run:
        ch_id = ch['id']
        ch_root = os.path.abspath(paths[ch['dir_key']])
        target_dir = resolve_tile_dir(ch_root, rel_tile_path)
        ch_tile = os.path.basename(target_dir)
        if ch_tile != dir_name and os.path.exists(target_dir):
            current_logger.warning(f"⚠️ 通道 [{ch_id}] 的 tile 目录名坐标有偏移，按容差匹配: {dir_name} -> {target_dir}")

        if os.path.exists(target_dir):
            # 切片名带 tile 前缀，统一换成锚点的名字才能和锚点切片对上
            files_dict = {
                anchor_slice_key(os.path.splitext(f)[0], ch_tile, dir_name): os.path.join(target_dir, f)
                for f in os.listdir(target_dir)
                if f.lower().endswith(('.tif', '.tiff')) and not f.startswith('.')
            }
            channel_files_indices[ch_id] = files_dict
            print(f" -> 关联通道 [{ch_id}] 找到切片: {len(files_dict)} 张")
        else:
            channel_files_indices[ch_id] = {}
            current_logger.warning(f"⚠️ 警告: 找不到对应的镜像文件夹: {target_dir}")

    print("======================================\n")

    # --- 5. 核心循环准备 ---
    pbar = tqdm(total=len(testnames_no_ext), desc=f"[{dir_name[:10]}] 准备启动...", position=i+1, leave=False)

    file_handles = {}
    csv_writers = {}
    row_counts = {}
    candidate_handles = {}
    candidate_writers = {}
    candidate_paths = {}
    instance_handles = {}
    instance_writers = {}
    instance_paths = {}
    image_status = {ch['id']: {} for ch in channels_to_run}
    part_paths = {}   # ch_id -> (临时 .part 路径, 正式 CSV 路径)
    tile_ok = False

    for ch in channels_to_run:
        ch_id = ch['id']
        ch_csv_path = os.path.join(derived['pATH_DET_RES'], f"{dir_name}_{ch_id}_result.csv")
        # 先写 .part，整个 tile 成功后才改名为正式 CSV（见函数末尾）。checkpoint 只看正式 CSV 是否存在：
        # 直接写正式文件的话，作业在 tile 中途被 LSF 墙钟杀掉或抛异常，会留下只有表头的 CSV，
        # 重跑时该 tile 被当成"已完成"静默跳过。
        part_paths[ch_id] = (ch_csv_path + '.part', ch_csv_path)
        f_ch = open(ch_csv_path + '.part', 'w', newline='', encoding='utf-8')
        file_handles[ch_id] = f_ch
        csv_writers[ch_id] = csv.writer(f_ch)
        row_counts[ch_id] = 0

        # 写入规范的表头，方便后期跑全脑 3D Z-linker 时精准读取
        csv_writers[ch_id].writerow(['slice_name', 'x1', 'y1', 'x2', 'y2', 'class', 'score', 'mean', 'z',
                                     'detection_id', 'source_image', 'raw_slice_name', 'raw_z',
                                     'score_type', 'intensity_region', 'parent_detection_ids'])
        if ch['model'] == 'yolo':
            candidates_path = os.path.join(
                derived['pATH_DET_RES'], f"{dir_name}_{ch_id}_candidates.csv")
            candidate_paths[ch_id] = (candidates_path + '.part', candidates_path)
            candidate_handles[ch_id] = open(
                candidates_path + '.part', 'w', newline='', encoding='utf-8')
            candidate_writers[ch_id] = csv.writer(candidate_handles[ch_id])
            candidate_writers[ch_id].writerow([
                'candidate_id', 'detection_id', 'suppressed_by_detection_id',
                'slice_name', 'z', 'source_image', 'patch_x', 'patch_y',
                'x1', 'y1', 'x2', 'y2', 'class', 'score',
                'decision', 'suppression_iou',
            ])
        elif ch['model'] == 'stardist':
            instances_path = os.path.join(
                derived['pATH_DET_RES'], f"{dir_name}_{ch_id}_instances.csv")
            instance_paths[ch_id] = (instances_path + '.part', instances_path)
            instance_handles[ch_id] = open(
                instances_path + '.part', 'w', newline='', encoding='utf-8')
            instance_writers[ch_id] = csv.writer(instance_handles[ch_id])
            instance_writers[ch_id].writerow([
                'detection_id', 'slice_name', 'z', 'source_image',
                'label', 'area_px', 'centroid_x', 'centroid_y',
                'polygon_xy_json',
            ])

    def write_detection(ch_id, row, source_image, score_type, intensity_region):
        import json
        ordinal = row_counts[ch_id]
        row_counts[ch_id] += 1
        det_id = stable_id("raw2d", source_image, ch_id, row[8],
                           ordinal, row[1:7])
        csv_writers[ch_id].writerow([
            *row, det_id, source_image, row[0], row[8],
            score_type, intensity_region,
            json.dumps([det_id], separators=(",", ":")),
        ])
        return det_id

    try:
        PREFETCH_DEPTH = 8  # 预取深度：降低以减少内存峰值压力
        prefetch_futures = {}
        # 每 GPU 多个 tile 进程时，按进程数分摊读图线程，避免整个作业的线程数成倍增长
        io_threads = max(4, 16 // config.get('detection_workers_per_gpu', 1))

        with ThreadPoolExecutor(max_workers=io_threads) as downloader_pool:

            pbar.set_description(f"[{dir_name[:10]}] 正在填装初始流水线...")

            # --- 1. 填装初始弹药：提前把前 PREFETCH_DEPTH 层抛给后台 ---
            for pre_z in range(min(PREFETCH_DEPTH, len(testnames_no_ext))):
                pre_name = testnames_no_ext[pre_z]
                for ch in channels_to_run:
                    ch_id = ch['id']
                    img_path = channel_files_indices[ch_id].get(pre_name)

                    if img_path and os.path.exists(img_path):
                        prefetch_futures[(pre_z, ch_id)] = downloader_pool.submit(fast_cloud_read, img_path)
                    else:
                        prefetch_futures[(pre_z, ch_id)] = None

            # --- 2. 正式启动 GPU 核心消费者循环 ---
            for z_idx, name_no_ext in enumerate(testnames_no_ext):
                current_z_real = z_idx * z_step + 1

                H0, W0 = 0, 0

                for ch in channels_to_run:
                    ch_id = ch['id']
                    pbar.set_description(f"Tile:[{dir_name[:10]}] | Z层:[{current_z_real}/{len(testnames_no_ext)}] | 检测通道:[{ch_id}]")
                    ch_model = ch['model']

                    # --- 先续上预取流水线，再取当前层 ---
                    # 续预取必须放在下面两个 continue 之前：否则某层缺图/读图失败时 z+8 永远不会被提交，
                    # 进而 z+16、z+24… 链式丢失，该通道从此每 8 层静默少一层。
                    future_z_idx = z_idx + PREFETCH_DEPTH
                    if future_z_idx < len(testnames_no_ext):
                        future_name = testnames_no_ext[future_z_idx]
                        future_img_path = channel_files_indices[ch_id].get(future_name)
                        if future_img_path and os.path.exists(future_img_path):
                            prefetch_futures[(future_z_idx, ch_id)] = downloader_pool.submit(fast_cloud_read, future_img_path)
                        else:
                            prefetch_futures[(future_z_idx, ch_id)] = None

                    future = prefetch_futures.pop((z_idx, ch_id), None)
                    if future is None:
                        image_status[ch_id][name_no_ext] = 'missing'
                        continue
                    img_raw = future.result()
                    if img_raw is None:
                        image_status[ch_id][name_no_ext] = 'unreadable'
                        continue
                    # The microscope pads tiles to equal depth with all-zero slices (~128 KB compressed
                    # TIFF; real slices are ~8 MB). Neither model detects anything on them (YOLO skips
                    # patches with max < 10; StarDist returned 0 on every blank slice), so skipping
                    # inference gives the same output. Checked by content, not file size, so a real
                    # image is never skipped.
                    if not img_raw.any():
                        image_status[ch_id][name_no_ext] = 'blank'
                        continue
                    image_status[ch_id][name_no_ext] = 'processed'

                    # --- GPU 推理图像预处理 ---
                    if len(img_raw.shape) == 3: img_raw = img_raw[:, :, 0]
                    if H0 == 0: H0, W0 = img_raw.shape[:2]

                    # --------- YOLO 单通道滑动窗口检测 ---------
                    if ch_model == 'yolo':
                        yolo_dp = dp.get('yolo', {})
                        norm_low = yolo_dp.get('norm_low', dp.get('normalize_PERCENTILE_LOW', 0.1))
                        norm_high = yolo_dp.get('norm_high', dp.get('normalize_PERCENTILE_HIGH', 99.9))
                        norm_img = normalize_for_detection(img_raw, norm_low, norm_high)
                        img_infer = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2BGR)

                        xsize, ysize, step_win = dp['xsize'], dp['ysize'], dp['step']
                        H_pad = padded_size(H0, ysize, step_win)
                        W_pad = padded_size(W0, xsize, step_win)

                        fullimg_pad = np.zeros((H_pad, W_pad, 3), dtype=np.uint8)
                        fullimg_pad[0:H0, 0:W0] = img_infer

                        conf_thresh = yolo_dp.get('conf_thresh', dp.get('conf_thresh', dp.get('tHRESHOLD', 0.25)))
                        nms_iou = yolo_dp.get('nms_iou', dp.get('nms_iou', dp.get('mINIOU', 0.45)))

                        raw_det_chunks = []
                        batch_patches = []
                        batch_coords = []
                        BATCH_SIZE = 4

                        def _flush_yolo_batch(patches, coords):
                            results = _global_models['yolo'].predict(patches, device=device, verbose=False, conf=conf_thresh, iou=nms_iou)
                            for k, res in enumerate(results):
                                if len(res.boxes) > 0:
                                    bx, by = coords[k]
                                    boxes = res.boxes.xyxy.cpu().numpy() + np.array([bx, by, bx, by])
                                    scores = res.boxes.conf.cpu().numpy()
                                    labels = res.boxes.cls.cpu().numpy()
                                    patch_coords = np.tile(np.array([[bx, by]]), (len(boxes), 1))
                                    raw_det_chunks.append(np.hstack((
                                        boxes, scores[:, np.newaxis], labels[:, np.newaxis],
                                        patch_coords)))

                        # 只取完整 patch：多切的窄 patch 会在 tile 右/下边缘检出过多细胞（见 patch_grid）
                        for x in patch_origins(W0, xsize, step_win):
                            for y in patch_origins(H0, ysize, step_win):
                                patch = fullimg_pad[y:y+ysize, x:x+xsize]
                                if patch.max() < 10: continue

                                batch_patches.append(patch)
                                batch_coords.append((x, y))

                                if len(batch_patches) == BATCH_SIZE:
                                    _flush_yolo_batch(batch_patches, batch_coords)
                                    batch_patches = []
                                    batch_coords = []

                        if batch_patches:
                            _flush_yolo_batch(batch_patches, batch_coords)

                        raw_detections = (np.concatenate(raw_det_chunks, axis=0)
                                          if raw_det_chunks else np.empty((0, 8)))
                        unique_labels = np.unique(raw_detections[:, 5]) if raw_detections.size > 0 else []
                        for lbl in unique_labels:
                            label_positions = np.flatnonzero(raw_detections[:, 5] == lbl)
                            label_data = raw_detections[label_positions]
                            cleaned_boxes, picked, suppressed = stitchDetection(
                                label_data[:, :5], return_trace=True)
                            class_str = yolo_classes.get(str(int(lbl)), "unknown")
                            accepted_ids = {}
                            for local_index, box in zip(picked, cleaned_boxes):
                                x1r = max(0, int(round(box[0]))); x2r = min(W0, int(round(box[2])))
                                y1r = max(0, int(round(box[1]))); y2r = min(H0, int(round(box[3])))
                                mean_val = (float(img_raw[y1r:y2r, x1r:x2r].mean())
                                            if y2r > y1r and x2r > x1r else 0.0)
                                accepted_ids[local_index] = write_detection(
                                    ch_id, [name_no_ext, box[0], box[1], box[2], box[3],
                                            class_str, box[4], mean_val, current_z_real],
                                    channel_files_indices[ch_id][name_no_ext],
                                    "yolo_confidence", "raw_rectangle")
                            for local_index, candidate in enumerate(label_data):
                                raw_index = int(label_positions[local_index])
                                winner_index, suppression_iou = suppressed.get(
                                    local_index, (None, ''))
                                candidate_writers[ch_id].writerow([
                                    stable_id('yolo_candidate', dir_name, ch_id,
                                              current_z_real, raw_index),
                                    accepted_ids.get(local_index, ''),
                                    accepted_ids.get(winner_index, ''),
                                    name_no_ext, current_z_real,
                                    channel_files_indices[ch_id][name_no_ext],
                                    candidate[6], candidate[7],
                                    *candidate[:4], class_str, candidate[4],
                                    'kept' if local_index in accepted_ids else 'suppressed_nms',
                                    suppression_iou,
                                ])

                    # --------- StarDist: 逐切片推断，直接写出 BBox ---------
                    elif ch_model == 'stardist':
                        from csbdeep.utils import normalize as csbdeep_normalize

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        sd_dp = dp.get('stardist', {})
                        sd_img = csbdeep_normalize(
                            img_raw.astype(np.float32),
                            sd_dp.get('norm_low', 1),
                            sd_dp.get('norm_high', 99.8),
                        )
                        labels, details = _global_models['stardist'].predict_instances(
                            sd_img, axes='YX',
                            n_tiles=tuple(sd_dp.get('n_tiles', [2, 2])),
                            prob_thresh=sd_dp.get('prob_thresh', 0.5),
                            nms_thresh=sd_dp.get('nms_thresh', 0.4),
                        )
                        for prop, score in stardist_regions_with_scores(labels, details, img_raw):
                            min_r, min_c, max_r, max_c = prop.bbox
                            det_id = write_detection(ch_id, [
                                name_no_ext, int(min_c), int(min_r), int(max_c), int(max_r),
                                "nucleus", score, float(prop.mean_intensity), current_z_real,
                            ], channel_files_indices[ch_id][name_no_ext],
                                "stardist_instance_probability", "raw_instance_mask")
                            coordinates = details.get('coord')
                            polygon = ''
                            if coordinates is not None and prop.label - 1 < len(coordinates):
                                polygon = json.dumps(np.asarray(
                                    coordinates[prop.label - 1]).T[:, ::-1].tolist(),
                                    separators=(',', ':'))
                            instance_writers[ch_id].writerow([
                                det_id, name_no_ext, current_z_real,
                                channel_files_indices[ch_id][name_no_ext],
                                prop.label, prop.area, prop.centroid[1],
                                prop.centroid[0], polygon,
                            ])

                pbar.update(1)
        tile_ok = True

    finally:
        for f in file_handles.values():
            f.close()
        for f in candidate_handles.values():
            f.close()
        for f in instance_handles.values():
            f.close()
        pbar.close()
        if not tile_ok:
            for part_path, _ in list(part_paths.values()) + list(candidate_paths.values()) + list(instance_paths.values()):
                if os.path.exists(part_path):
                    os.remove(part_path)

    for ch in channels_to_run:
        ch_id = ch['id']
        images = []
        for slice_name in testnames_no_ext:
            source_path = channel_files_indices[ch_id].get(slice_name)
            row = {'slice_name': slice_name,
                   'status': image_status[ch_id].get(slice_name, 'not_processed')}
            if source_path and os.path.isfile(source_path):
                row.update(file_stamp(source_path))
            else:
                row['path'] = source_path or ''
            images.append(row)
        atomic_json(
            os.path.join(derived['pATH_DET_RES'],
                         f'{dir_name}_{ch_id}_inputs.json'),
            {'tile_name': dir_name, 'channel': ch_id,
             'route': ch, 'detection_params': dp,
             'image_fingerprint': 'size_and_mtime_ns',
             'images': images, 'rows_written': row_counts[ch_id],
             'output_size': os.path.getsize(part_paths[ch_id][0]),
             'output_sha256': file_sha256(part_paths[ch_id][0]),
             'candidate_output_size': (os.path.getsize(candidate_paths[ch_id][0])
                                       if ch_id in candidate_paths else None),
             'candidate_output_sha256': (file_sha256(candidate_paths[ch_id][0])
                                         if ch_id in candidate_paths else None),
             'instance_output_size': (os.path.getsize(instance_paths[ch_id][0])
                                      if ch_id in instance_paths else None),
             'instance_output_sha256': (file_sha256(instance_paths[ch_id][0])
                                        if ch_id in instance_paths else None)})

    for part_path, final_path in list(candidate_paths.values()) + list(instance_paths.values()):
        os.replace(part_path, final_path)
    for part_path, final_path in part_paths.values():
        os.replace(part_path, final_path)
    # =========================================================
    # 步骤 6: 彻底移除局部统计，仅做内存清理与退出
    # =========================================================
    n_blank = {ch_id: sum(s == 'blank' for s in st.values())
               for ch_id, st in image_status.items()}
    blank_note = (f" (skipped all-zero padding slices: {n_blank})" if any(n_blank.values()) else "")
    print(f"✅ Tile {dir_name}{progress} 2D detection finished for all channels; results written.{blank_note}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 返回空列表，因为我们不再向主进程回传冗余的内存数据
    return [], dir_name

def process_single_tile_wrapper(args):
    return process_single_tile(*args)

def run_tile_process(config, gpu_id, task):
    """独立子进程入口：加载模型 → 处理一个 tile → 进程退出。

    TF/StarDist 反复 predict 会在进程里持续累积内存（实测每个 worker 约 8 GB/小时，且跨 tile 不回落），
    长寿命 worker 跑几个小时后会把作业顶到内存上限被 OOM 杀掉。每个 tile 用新进程，退出时内存全部归还；
    代价是每个 tile 多约 25 秒模型加载。
    """
    init_worker(config, gpu_id)
    try:
        process_single_tile_wrapper(task)
    except BaseException:
        logger.exception(f"❌ Tile {os.path.basename(task[1])} 检测出错")
        raise
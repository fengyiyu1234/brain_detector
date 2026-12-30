"""Train the neuron / glia YOLO detector on one data version, with train6's settings, except that half of the
images keep a full frame and validation adds no border (src/training/full_frame.py).

Reads <data>/split.csv (src/training/split_samples.py), copies the images to a local work folder, trains,
then scores best.pt and any --compare weights on the val samples: all images, the user's own labels, and
hard examples separately (metrics.csv). GPU use is logged while training (gpu_usage.csv).

  python -m src.training.train_yolo --data <Fengyi_trainingData>/VER4 --weights yolo26l.pt \
      --out <MADM_training>/runs/ver4 --work $TMPDIR/ver4 --epochs 200 --patience 50 \
      --close-mosaic 20 --warmup-epochs 10 --compare <train6 best.pt>
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

NAMES = {0: "neuron", 1: "glia"}

# From train6_100926/args.yaml; every other option is the Ultralytics default there too.
TRAIN6 = dict(
    imgsz=512, batch=32, optimizer="MuSGD", lr0=0.01, lrf=0.01, momentum=0.9, weight_decay=0.0005,
    warmup_bias_lr=0.0, seed=300, deterministic=True,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.6, degrees=180.0, translate=0.3, scale=0.2, shear=0.0, perspective=0.0,
    flipud=0.5, fliplr=0.5, mosaic=0.5, mixup=0.05, cutmix=0.0, copy_paste=0.0)


def train6_augmentations() -> list:
    import albumentations as A
    return [
        A.CLAHE(clip_limit=(1.0, 4.0), tile_grid_size=(8, 8), p=0.2),
        A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2), p=0.2),
        A.RandomGamma(gamma_limit=(80, 120), p=0.2),
        A.OneOf([A.Blur(blur_limit=(3, 5), p=1.0), A.MedianBlur(blur_limit=(3, 5), p=1.0),
                 A.GaussianBlur(blur_limit=(5, 5), sigma_limit=(0.5, 3.0), p=1.0)], p=0.1),
        A.OneOf([A.Morphological(scale=(3, 3), operation="erosion", p=1.0),
                 A.Morphological(scale=(3, 3), operation="dilation", p=1.0)], p=0.1),
        A.GaussNoise(std_range=(0.01, 0.05), mean_range=(0.0, 0.0), per_channel=True, p=0.1),
        A.OneOf([A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
                 A.UnsharpMask(blur_limit=(3, 5), sigma_limit=(0.0, 0.0), alpha=(0.2, 0.5), threshold=10,
                               p=1.0)], p=0.05),
    ]


def prepare(data: str, work: str) -> dict[str, str]:
    """Copy images + labels to work/{train,val}; return one data yaml per val subset."""
    table = pd.read_csv(os.path.join(data, "split.csv"))
    jobs = []
    for r in table.itertuples():
        stem = os.path.splitext(r.file)[0]
        jobs.append((f"{data}/{r.folder}/images/{r.file}", f"{work}/{r.split}/images/{r.file}"))
        jobs.append((f"{data}/{r.folder}/labels/{stem}.txt", f"{work}/{r.split}/labels/{stem}.txt"))
    for s in ("train", "val"):
        for d in ("images", "labels"):
            os.makedirs(f"{work}/{s}/{d}")
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: shutil.copyfile(*j), jobs))
    val = table[table["split"] == "val"]
    hard = val["source"].str.startswith("hardmine")
    out = {}
    for name, part in (("all", val), ("own", val[~hard]), ("hard", val[hard])):
        with open(f"{work}/val_{name}.txt", "w") as f:
            f.writelines(f"{work}/val/images/{x}\n" for x in part["file"])
        out[name] = f"{work}/data_{name}.yaml"
        with open(out[name], "w") as f:
            yaml.safe_dump(dict(path=work, train="train/images", val=f"val_{name}.txt", names=NAMES), f)
    print(f"Copied {len(table)} images: train {len(table) - len(val)}, val {len(val)} (hard {hard.sum()})")
    return out


def score(weights: str, yamls: dict[str, str], out: str, label: str) -> list[dict]:
    from ultralytics import YOLO
    rows = []
    for subset, data in yamls.items():
        m = YOLO(weights).val(data=data, imgsz=TRAIN6["imgsz"], batch=TRAIN6["batch"], project=out,
                              name=f"val_{label}_{subset}", plots=True, verbose=False,
                              rect=False)    # rect=True would add a border the pipeline does not have
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            rows.append(dict(model=label, val=subset, cls=NAMES[int(c)], precision=p, recall=r, mAP50=ap50,
                             mAP50_95=ap))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True, help="new folder for this run")
    ap.add_argument("--work", required=True, help="new local folder for the copied images")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--patience", type=int, required=True)
    ap.add_argument("--close-mosaic", type=int, required=True)
    ap.add_argument("--warmup-epochs", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--compare", nargs="*", default=[], help="other weights to score on the same val images")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"[FATAL] {a.out} already exists")
    out = os.path.abspath(a.out)
    yamls = prepare(os.path.abspath(a.data), os.path.abspath(a.work))

    from ultralytics import YOLO
    from src.training.full_frame import FullFrameTrainer
    model = YOLO(a.weights)
    usage = f"{out}/gpu_usage.csv"
    monitor = []

    def start(trainer):
        cmd = ["nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,memory.used", "--format=csv,nounits",
               "-l", "2", "-f", usage]
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            cmd += ["-i", os.environ["CUDA_VISIBLE_DEVICES"]]
        monitor.append(subprocess.Popen(cmd))

    model.add_callback("on_train_start", start)
    try:
        model.train(trainer=FullFrameTrainer, data=yamls["all"], project=os.path.dirname(out),
                    name=os.path.basename(out), device=0, epochs=a.epochs,
                    patience=a.patience, close_mosaic=a.close_mosaic,
                    warmup_epochs=a.warmup_epochs, workers=a.workers,
                    augmentations=train6_augmentations(), **TRAIN6)
    finally:
        for p in monitor:
            p.terminate()
            p.wait()
    shutil.copyfile(f"{a.data}/split.csv", f"{out}/split.csv")
    u = pd.read_csv(usage, skipinitialspace=True)
    util, mem = u["utilization.gpu [%]"], u["memory.used [MiB]"]
    print(f"GPU use while training: mean {util.mean():.0f}%, median {util.median():.0f}%, "
          f"below 30% in {(util < 30).mean():.0%} of {len(u)} samples; peak memory {mem.max()} MiB")

    rows = score(f"{out}/weights/best.pt", yamls, out, os.path.basename(out))
    for w in a.compare:
        rows += score(w, yamls, out, os.path.splitext(os.path.basename(w))[0])
    table = pd.DataFrame(rows).round(4)
    table.to_csv(f"{out}/metrics.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

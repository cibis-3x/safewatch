"""
SafeWatch — YOLOv9 Multi-Hazard Training Script
================================================
Run this on Google Colab Pro (T4/A100 GPU) or local CUDA machine.

Usage:
    python train.py --mode prepare   # download + merge datasets
    python train.py --mode train     # train YOLOv9
    python train.py --mode evaluate  # evaluate best checkpoint
    python train.py --mode export    # export to ONNX for deployment
"""

import os
import sys
import argparse
import subprocess
import shutil
import yaml
import json
from pathlib import Path


# ─── CONFIG ────────────────────────────────────────────────────────────────────

CONFIG = {
    "project_name": "safewatch",
    "model":        "yolov9c.pt",        # yolov9c = balanced speed/accuracy
    "img_size":     640,
    "epochs":       100,
    "batch_size":   16,                  # reduce to 8 if OOM on Colab free tier
    "patience":     15,                  # early stopping patience
    "workers":      4,
    "device":       "0",                 # "0" for GPU, "cpu" for CPU
    "lr0":          0.01,
    "lrf":          0.01,
    "momentum":     0.937,
    "weight_decay": 0.0005,
    "warmup_epochs":3,
    "data_root":    "datasets/safewatch",
    "output_dir":   "runs/safewatch",
}

# 8 hazard classes — order matters for class IDs
CLASSES = [
    "fire",           # 0  — severity 10
    "smoke",          # 1  — severity 9
    "zone_intrusion", # 2  — severity 8
    "person_fall",    # 3  — severity 8
    "no_helmet",      # 4  — severity 7
    "no_vest",        # 5  — severity 6
    "no_gloves",      # 6  — severity 5
    "no_goggles",     # 7  — severity 4
]

# Severity weights for UHPS (Unified Hazard Priority Score)
SEVERITY_WEIGHTS = {
    "fire":           10,
    "smoke":          9,
    "zone_intrusion": 8,
    "person_fall":    8,
    "no_helmet":      7,
    "no_vest":        6,
    "no_gloves":      5,
    "no_goggles":     4,
}

# Roboflow dataset URLs (public — no API key needed for universe downloads)
# Replace with your Roboflow API key for private datasets
ROBOFLOW_DATASETS = [
    {
        "name":    "construction-safety-ppe",
        "url":     "https://universe.roboflow.com/construction-hazard-detection/construction-safety-gsnvb",
        "classes": ["no_helmet", "no_vest", "person"],
        "notes":   "PPE compliance dataset — 10k+ images",
    },
    {
        "name":    "fire-smoke-detection",
        "url":     "https://universe.roboflow.com/fire-detection-ys5pi/fire-and-smoke-uvtpf",
        "classes": ["fire", "smoke"],
        "notes":   "Fire and smoke outdoor/indoor — 8k images",
    },
]


# ─── STEP 1: INSTALL DEPENDENCIES ──────────────────────────────────────────────

def install_dependencies():
    print("\n[1/4] Installing dependencies...")
    packages = [
        "ultralytics>=8.0.0",
        "roboflow",
        "albumentations",
        "wandb",
        "onnx",
        "onnxruntime",
        "opencv-python",
        "matplotlib",
        "seaborn",
        "PyYAML",
    ]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q"] + packages,
        check=True
    )
    print("   Dependencies installed.")


# ─── STEP 2: DATASET DOWNLOAD + PREPARE ────────────────────────────────────────

def prepare_dataset():
    """
    Downloads datasets from Roboflow and merges them into a
    unified YOLO-format dataset with consistent class IDs.

    Directory structure created:
        datasets/safewatch/
            images/
                train/   (~28k images)
                val/     (~5k images)
                test/    (~2k images)
            labels/
                train/
                val/
                test/
            data.yaml
    """
    print("\n[2/4] Preparing dataset...")

    root = Path(CONFIG["data_root"])
    for split in ["train", "val", "test"]:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels"  / split).mkdir(parents=True, exist_ok=True)

    # ── Option A: Download from Roboflow (requires API key) ──────────────────
    # Uncomment and add your key if you have Roboflow access:
    #
    # from roboflow import Roboflow
    # rf = Roboflow(api_key="YOUR_API_KEY_HERE")
    # project = rf.workspace("your-workspace").project("safewatch-v1")
    # dataset = project.version(1).download("yolov9")

    # ── Option B: Manual dataset merge ───────────────────────────────────────
    # If you downloaded datasets manually, place them in:
    #   datasets/raw/construction_ppe/   (YOLO format)
    #   datasets/raw/fire_smoke/         (YOLO format)
    #   datasets/raw/zone_intrusion/     (YOLO format)
    # Then run merge_manual_datasets() below.

    # ── Write data.yaml ───────────────────────────────────────────────────────
    data_yaml = {
        "path":  str(root.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    len(CLASSES),
        "names": CLASSES,
    }
    yaml_path = root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"   data.yaml written to {yaml_path}")
    print(f"   Classes ({len(CLASSES)}): {CLASSES}")
    print("\n   ACTION REQUIRED: Place your downloaded dataset images/labels into:")
    print(f"   {root}/images/train  and  {root}/labels/train  etc.")
    print("   Then run --mode train\n")

    return str(yaml_path)


def merge_manual_datasets(raw_dir="datasets/raw", output_dir=None):
    """
    Merges manually downloaded YOLO-format datasets.
    Each raw subdirectory must have:
        images/train/, images/val/, labels/train/, labels/val/
    and a class_map.json mapping original class names to SafeWatch class names.

    Example class_map.json for a fire/smoke dataset:
        {"0": "fire", "1": "smoke"}
    """
    if output_dir is None:
        output_dir = CONFIG["data_root"]

    raw_path = Path(raw_dir)
    out_path = Path(output_dir)

    total_copied = 0
    for dataset_dir in raw_path.iterdir():
        if not dataset_dir.is_dir():
            continue

        class_map_file = dataset_dir / "class_map.json"
        if not class_map_file.exists():
            print(f"   Skipping {dataset_dir.name} — no class_map.json")
            continue

        with open(class_map_file) as f:
            class_map = json.load(f)  # {"0": "fire", "1": "smoke"}

        # Build old_id -> new_id mapping
        id_map = {}
        for old_id_str, class_name in class_map.items():
            if class_name in CLASSES:
                id_map[int(old_id_str)] = CLASSES.index(class_name)

        for split in ["train", "val", "test"]:
            img_src = dataset_dir / "images" / split
            lbl_src = dataset_dir / "labels" / split
            if not img_src.exists():
                continue

            img_dst = out_path / "images" / split
            lbl_dst = out_path / "labels" / split

            for img_file in img_src.glob("*.jpg"):
                lbl_file = lbl_src / img_file.with_suffix(".txt").name
                if not lbl_file.exists():
                    continue

                # Remap class IDs in label file
                new_lines = []
                with open(lbl_file) as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        old_id = int(parts[0])
                        if old_id not in id_map:
                            continue
                        parts[0] = str(id_map[old_id])
                        new_lines.append(" ".join(parts))

                if new_lines:
                    # Use dataset name as prefix to avoid filename collisions
                    prefix = dataset_dir.name + "_"
                    shutil.copy(img_file, img_dst / (prefix + img_file.name))
                    with open(lbl_dst / (prefix + lbl_file.name), "w") as f:
                        f.write("\n".join(new_lines))
                    total_copied += 1

    print(f"   Merged {total_copied} labeled images from {raw_dir}")


# ─── STEP 3: AUGMENTATION PIPELINE ─────────────────────────────────────────────

def get_augmentation_pipeline():
    """
    Returns an Albumentations pipeline for offline augmentation.
    YOLOv9's built-in augmentation handles most online aug,
    but offline aug is useful to oversample rare classes (fire, fall).
    """
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        import cv2
    except ImportError:
        print("   albumentations not installed. Skipping offline augmentation.")
        return None

    pipeline = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.6
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.5
        ),
        A.GaussNoise(var_limit=(10, 50), p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.RandomRain(p=0.1),          # simulate rain occlusion on site
        A.CLAHE(p=0.2),               # enhance contrast for smoke detection
        A.Perspective(scale=(0.02, 0.05), p=0.3),
        A.CoarseDropout(              # simulate partial occlusion
            max_holes=8,
            max_height=40,
            max_width=40,
            p=0.2
        ),
    ], bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3
    ))

    return pipeline


def augment_rare_classes(data_dir, target_count=2000):
    """
    Augments images containing rare classes (fire, person_fall)
    to reach target_count samples per class.
    Call this BEFORE training if your fire/fall class is underrepresented.
    """
    import cv2
    import numpy as np

    pipeline = get_augmentation_pipeline()
    if pipeline is None:
        return

    rare_classes = ["fire", "person_fall"]  # class IDs 0 and 3
    rare_ids     = [CLASSES.index(c) for c in rare_classes]

    train_img_dir = Path(data_dir) / "images" / "train"
    train_lbl_dir = Path(data_dir) / "labels" / "train"

    for class_id, class_name in zip(rare_ids, rare_classes):
        # Find all images containing this class
        relevant = []
        for lbl_file in train_lbl_dir.glob("*.txt"):
            with open(lbl_file) as f:
                ids = [int(l.split()[0]) for l in f if l.strip()]
            if class_id in ids:
                img_file = train_img_dir / lbl_file.with_suffix(".jpg").name
                if img_file.exists():
                    relevant.append((img_file, lbl_file))

        current = len(relevant)
        needed  = max(0, target_count - current)
        print(f"   {class_name}: {current} existing → augmenting {needed} more")

        for i in range(needed):
            img_path, lbl_path = relevant[i % len(relevant)]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]

            bboxes, labels = [], []
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        labels.append(int(parts[0]))
                        bboxes.append([float(x) for x in parts[1:]])

            try:
                result = pipeline(
                    image=img,
                    bboxes=bboxes,
                    class_labels=labels
                )
            except Exception:
                continue

            aug_name = f"aug_{class_name}_{i:05d}"
            out_img  = train_img_dir / f"{aug_name}.jpg"
            out_lbl  = train_lbl_dir / f"{aug_name}.txt"

            cv2.imwrite(
                str(out_img),
                cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
            )
            with open(out_lbl, "w") as f:
                for cls, box in zip(result["class_labels"], result["bboxes"]):
                    f.write(f"{cls} {' '.join(f'{v:.6f}' for v in box)}\n")

    print("   Augmentation complete.")


# ─── STEP 4: TRAIN ─────────────────────────────────────────────────────────────

def train(data_yaml_path=None):
    """
    Trains YOLOv9 using Ultralytics API.
    All hyperparameters are set in CONFIG above.
    Results saved to runs/safewatch/
    """
    from ultralytics import YOLO
    import wandb

    if data_yaml_path is None:
        data_yaml_path = str(Path(CONFIG["data_root"]) / "data.yaml")

    print("\n[3/4] Starting YOLOv9 training...")
    print(f"   Model:      {CONFIG['model']}")
    print(f"   Dataset:    {data_yaml_path}")
    print(f"   Epochs:     {CONFIG['epochs']}")
    print(f"   Batch size: {CONFIG['batch_size']}")
    print(f"   Image size: {CONFIG['img_size']}")

    # Optional: W&B logging (comment out if you don't have an account)
    try:
        wandb.init(
            project="safewatch-yolov9",
            config=CONFIG,
            tags=["yolov9", "multi-hazard", "construction-safety"],
        )
    except Exception:
        print("   W&B not configured — skipping experiment logging.")

    model = YOLO(CONFIG["model"])

    results = model.train(
        data      = data_yaml_path,
        epochs    = CONFIG["epochs"],
        imgsz     = CONFIG["img_size"],
        batch     = CONFIG["batch_size"],
        patience  = CONFIG["patience"],
        workers   = CONFIG["workers"],
        device    = CONFIG["device"],
        project   = CONFIG["output_dir"],
        name      = "train",
        exist_ok  = True,

        # Optimizer
        optimizer = "AdamW",
        lr0       = CONFIG["lr0"],
        lrf       = CONFIG["lrf"],
        momentum  = CONFIG["momentum"],
        weight_decay = CONFIG["weight_decay"],
        warmup_epochs = CONFIG["warmup_epochs"],

        # Built-in augmentation (Ultralytics mosaic + mixup)
        mosaic    = 1.0,
        mixup     = 0.15,
        copy_paste = 0.1,
        degrees   = 10.0,
        translate = 0.1,
        scale     = 0.5,
        flipud    = 0.0,
        fliplr    = 0.5,
        hsv_h     = 0.015,
        hsv_s     = 0.7,
        hsv_v     = 0.4,

        # Logging
        plots     = True,
        save      = True,
        save_period = 10,
        verbose   = True,
    )

    print(f"\n   Training complete!")
    print(f"   Best model: {CONFIG['output_dir']}/train/weights/best.pt")
    print(f"   Results:    {CONFIG['output_dir']}/train/results.csv")

    return results


# ─── STEP 5: EVALUATE ──────────────────────────────────────────────────────────

def evaluate():
    """
    Runs evaluation on the test set and prints per-class metrics.
    These numbers go directly into your IEEE paper Table 1.
    """
    from ultralytics import YOLO

    best_weights = Path(CONFIG["output_dir"]) / "train" / "weights" / "best.pt"
    data_yaml    = Path(CONFIG["data_root"]) / "data.yaml"

    if not best_weights.exists():
        print(f"   ERROR: No trained model found at {best_weights}")
        print("   Run --mode train first.")
        return

    print("\n[Evaluation] Running on test split...")
    model   = YOLO(str(best_weights))
    metrics = model.val(
        data    = str(data_yaml),
        split   = "test",
        imgsz   = CONFIG["img_size"],
        batch   = 16,
        device  = CONFIG["device"],
        plots   = True,
        verbose = True,
    )

    print("\n─── Per-class metrics (for IEEE Table 1) ───")
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'mAP50':>10}")
    print("─" * 62)

    for i, cls in enumerate(CLASSES):
        p  = metrics.box.p[i]  if hasattr(metrics.box, 'p')  else 0
        r  = metrics.box.r[i]  if hasattr(metrics.box, 'r')  else 0
        f1 = 2*p*r/(p+r+1e-9)
        ap = metrics.box.ap50[i] if hasattr(metrics.box, 'ap50') else 0
        print(f"{cls:<20} {p:>10.3f} {r:>10.3f} {f1:>10.3f} {ap:>10.3f}")

    print("─" * 62)
    print(f"{'mAP@0.5':<40} {metrics.box.map50:>10.3f}")
    print(f"{'mAP@0.5:0.95':<40} {metrics.box.map:>10.3f}")

    # Benchmark inference speed
    import time, cv2, numpy as np
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    warmup_runs = 10
    bench_runs  = 100

    for _ in range(warmup_runs):
        model.predict(dummy, verbose=False)

    t0 = time.time()
    for _ in range(bench_runs):
        model.predict(dummy, verbose=False, imgsz=640)
    elapsed = time.time() - t0

    fps = bench_runs / elapsed
    ms  = elapsed / bench_runs * 1000
    print(f"\n   Inference speed: {fps:.1f} FPS  ({ms:.1f} ms/frame)")
    print("   (Report this in your IEEE paper methodology section)")


# ─── STEP 6: EXPORT ────────────────────────────────────────────────────────────

def export_model():
    """
    Exports the trained model to ONNX format for deployment.
    The ONNX model runs on CPU via onnxruntime — no PyTorch needed in production.
    """
    from ultralytics import YOLO

    best_weights = Path(CONFIG["output_dir"]) / "train" / "weights" / "best.pt"
    if not best_weights.exists():
        print(f"   ERROR: {best_weights} not found. Train first.")
        return

    print("\n[4/4] Exporting model to ONNX...")
    model = YOLO(str(best_weights))

    model.export(
        format  = "onnx",
        imgsz   = CONFIG["img_size"],
        dynamic = False,
        simplify = True,
        opset   = 17,
    )

    onnx_path = best_weights.with_suffix(".onnx")
    print(f"   ONNX model saved: {onnx_path}")
    print("   Use this in the FastAPI backend for CPU inference.")

    # Also export TorchScript for mobile
    model.export(format="torchscript", imgsz=CONFIG["img_size"])
    print("   TorchScript model also exported for mobile deployment.")


# ─── COLAB SETUP HELPER ────────────────────────────────────────────────────────

COLAB_SETUP = """
# ════════════════════════════════════════════════════════
#  GOOGLE COLAB SETUP — Run this in a Colab cell first
# ════════════════════════════════════════════════════════

# 1. Mount Google Drive (to save checkpoints)
from google.colab import drive
drive.mount('/content/drive')

# 2. Clone repo and install
!git clone https://github.com/YOUR_USERNAME/safewatch.git
%cd safewatch
!pip install -q ultralytics roboflow albumentations wandb

# 3. Download dataset from Roboflow
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("YOUR_WORKSPACE").project("safewatch-multihazard")
dataset = project.version(1).download("yolov9")

# 4. Train
!python train.py --mode train

# 5. Copy best model to Drive
import shutil
shutil.copy(
    'runs/safewatch/train/weights/best.pt',
    '/content/drive/MyDrive/safewatch_best.pt'
)
"""


# ─── CLI ENTRY POINT ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SafeWatch YOLOv9 Training Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["prepare", "train", "evaluate", "export", "augment", "colab"],
        default="train",
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Path to data.yaml (optional override)",
    )
    args = parser.parse_args()

    if args.mode == "prepare":
        install_dependencies()
        prepare_dataset()

    elif args.mode == "train":
        install_dependencies()
        data_path = args.data or str(Path(CONFIG["data_root"]) / "data.yaml")
        if not Path(data_path).exists():
            print(f"ERROR: {data_path} not found. Run --mode prepare first.")
            sys.exit(1)
        train(data_path)

    elif args.mode == "evaluate":
        evaluate()

    elif args.mode == "export":
        export_model()

    elif args.mode == "augment":
        augment_rare_classes(CONFIG["data_root"])

    elif args.mode == "colab":
        print(COLAB_SETUP)


if __name__ == "__main__":
    main()

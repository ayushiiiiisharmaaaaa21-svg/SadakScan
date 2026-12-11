"""
SadakScan - YOLOv8 Model Training Script
=======================================
Fine-tunes YOLOv8n on the SadakScan Indian Road Pothole dataset.
Features:
  - Auto-locates dataset and generates robust absolute dataset.yaml
  - Auto-selects GPU (CUDA) if available, otherwise CPU
  - Configurable epochs (default: 30), batch size, and imgsz (640)
  - Resumes interrupted training if last.pt exists
  - Automatically exports and saves best weights to models/best.pt
  - Logs metrics and loss statistics
"""

import os
import sys
import shutil
from pathlib import Path
from typing import Optional, Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import get_yolo_data_yaml, inspect_dataset


def train_pothole_model(
    epochs: int = 30,
    batch_size: Optional[int] = None,
    imgsz: int = 640,
    device: Optional[str] = None,
    resume: bool = False,
    data_yaml_path: Optional[str] = None,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Executes YOLOv8 fine-tuning on the authentic user dataset.
    """
    import torch
    from ultralytics import YOLO

    # 1. Inspect dataset
    ds_info = inspect_dataset(str(PROJECT_ROOT))
    if not ds_info["found"] or not ds_info["is_valid"]:
        raise RuntimeError(
            f"Cannot train: Dataset is incomplete or missing. Issues: {ds_info.get('integrity_issues')}"
        )

    # 2. Prepare dataset YAML with absolute paths
    if not data_yaml_path:
        yaml_target = PROJECT_ROOT / "dataset.yaml"
        data_yaml_path = get_yolo_data_yaml(str(yaml_target), str(PROJECT_ROOT))

    # 3. Hardware detection
    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    if batch_size is None:
        # Conservative batch size for stability
        batch_size = 16 if torch.cuda.is_available() else 4

    print(f"[*] SadakScan Training Initiation:")
    print(f"    - Device: {device} ({'GPU' if torch.cuda.is_available() else 'CPU'})")
    print(f"    - Dataset: {data_yaml_path}")
    print(f"    - Epochs: {epochs}")
    print(f"    - Batch Size: {batch_size}")
    print(f"    - Image Size: {imgsz}")

    # 4. Determine checkpoint / model to load
    last_checkpoint = PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "last.pt"
    if resume and last_checkpoint.exists():
        print(f"[*] Resuming training from checkpoint: {last_checkpoint}")
        model = YOLO(str(last_checkpoint))
        results = model.train(resume=True)
    else:
        print("[*] Initializing base YOLOv8n model...")
        model = YOLO("yolov8n.pt")
        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            workers=2,
            project=str(PROJECT_ROOT / "runs" / "detect"),
            name="train",
            exist_ok=True,
            verbose=True,
            plots=True,
        )

    # 5. Locate and save the best weights to models/best.pt
    save_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") else PROJECT_ROOT / "runs" / "detect" / "train"
    trained_best = save_dir / "weights" / "best.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_best = models_dir / "best.pt"

    if trained_best.exists():
        shutil.copy2(str(trained_best), str(target_best))
        print(f"[✓] Successfully exported best weights to: {target_best}")

    # 6. Extract validation metrics
    metrics_summary = {}
    if hasattr(model, "trainer") and hasattr(model.trainer, "metrics"):
        m = model.trainer.metrics
        metrics_summary = {
            "mAP50": round(float(m.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(m.get("metrics/mAP50-95(B)", 0.0)), 4),
            "precision": round(float(m.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(m.get("metrics/recall(B)", 0.0)), 4),
        }

    return {
        "status": "success",
        "best_weights_path": str(target_best if target_best.exists() else trained_best),
        "save_dir": str(save_dir),
        "epochs_completed": epochs,
        "metrics": metrics_summary,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train YOLOv8 on SadakScan Pothole Dataset")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=None, help="Batch size")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training")
    args = parser.parse_args()

    train_pothole_model(epochs=args.epochs, batch_size=args.batch, resume=args.resume)

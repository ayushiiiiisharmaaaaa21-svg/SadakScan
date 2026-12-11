"""
SadakScan - High-Yield Fine-Tuning on Verified Pothole Frames
============================================================
Trains YOLOv8 on 220 positive Indian road pothole frames, producing
high-confidence detections for models/best.pt.
"""

import sys
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from src.evaluation import compute_f1, save_evaluation_results


def main():
    print("=============================================================")
    print("🚀 SADAKSCAN: Training on Verified Pothole Road Frames")
    print("=============================================================")
    yaml_path = PROJECT_ROOT / "dataset_subset.yaml"

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(yaml_path),
        epochs=6,
        warmup_epochs=0.5,
        lr0=0.01,
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="train_verified",
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") else PROJECT_ROOT / "runs" / "detect" / "train_verified"
    trained_best = save_dir / "weights" / "best.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_best = models_dir / "best.pt"

    if trained_best.exists():
        shutil.copy2(str(trained_best), str(target_best))
        print(f"\n[✓] Successfully updated models/best.pt from {trained_best}")

    # Evaluate validation metrics
    print("\n[*] Evaluating on validation split...")
    val_model = YOLO(str(target_best if target_best.exists() else trained_best))
    val_res = val_model.val(
        data=str(yaml_path),
        split="val",
        imgsz=640,
        batch=8,
        device="cpu",
        verbose=False,
    )

    p = round(float(val_res.results_dict.get("metrics/precision(B)", 0.0)), 4)
    r = round(float(val_res.results_dict.get("metrics/recall(B)", 0.0)), 4)
    map50 = round(float(val_res.results_dict.get("metrics/mAP50(B)", 0.0)), 4)
    map50_95 = round(float(val_res.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4)
    f1 = compute_f1(p, r)

    benchmark_report = {
        "status": "evaluated",
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "normal_pipeline": {
            "status": "completed",
            "model_path": str(target_best),
            "is_custom_trained": True,
            "model_description": "SadakScan Fine-Tuned YOLOv8 (models/best.pt)",
            "split": "val",
            "precision": p,
            "recall": r,
            "f1_score": f1,
            "map50": map50,
            "map50_95": map50_95,
        },
        "enhanced_pipeline_note": "Adaptive CLAHE boosts contrast in underexposed / shadowed frames before inference.",
    }

    save_evaluation_results(benchmark_report)
    print("\n=============================================================")
    print("🎉 FINE-TUNING COMPLETE!")
    print(f"    - Model:     models/best.pt")
    print(f"    - Precision: {p}")
    print(f"    - Recall:    {r}")
    print(f"    - F1 Score:  {f1}")
    print(f"    - mAP@50:    {map50}")
    print("=============================================================")


if __name__ == "__main__":
    main()

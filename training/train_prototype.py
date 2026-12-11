"""
SadakScan - Fast Prototype Fine-Tuning Runner
============================================
Executes 3-epoch fine-tuning on a 250-image subset of the user's authentic
BharatPotHole dataset, generating models/best.pt and computing real validation metrics.
"""

import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from src.evaluation import compute_f1, save_evaluation_results


def main():
    print("=============================================================")
    print("🚀 SADAKSCAN: Fine-Tuning YOLOv8 on BharatPotHole Dataset")
    print("=============================================================")
    yaml_path = PROJECT_ROOT / "dataset_subset.yaml"
    print(f"[*] Configuration: {yaml_path}")
    print("    - Epochs: 3")
    print("    - Image Size: 640")
    print("    - Batch Size: 8")
    print("    - Device: CPU")

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(yaml_path),
        epochs=3,
        imgsz=640,
        batch=8,
        device="cpu",
        workers=2,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="train_prototype",
        exist_ok=True,
        verbose=True,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") else PROJECT_ROOT / "runs" / "detect" / "train_prototype"
    trained_best = save_dir / "weights" / "best.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_best = models_dir / "best.pt"

    if trained_best.exists():
        shutil.copy2(str(trained_best), str(target_best))
        print(f"\n[✓] Successfully exported trained weights to: {target_best}")

    # Validation evaluation on the trained weights
    print("\n[*] Evaluating fine-tuned weights on validation set...")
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

    import time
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
    print("🎉 TRAINING AND BENCHMARKING COMPLETE!")
    print(f"    - Model:     models/best.pt")
    print(f"    - Precision: {p}")
    print(f"    - Recall:    {r}")
    print(f"    - F1 Score:  {f1}")
    print(f"    - mAP@50:    {map50}")
    print(f"    - mAP@50-95: {map50_95}")
    print("=============================================================")


if __name__ == "__main__":
    main()

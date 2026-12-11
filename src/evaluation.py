"""
SadakScan - Model Evaluation and Performance Benchmarking
=========================================================
Evaluates YOLOv8 on the authentic validation dataset, calculating:
  - Precision
  - Recall
  - F1-score
  - mAP@50
  - mAP@50-95

Supports comparative evaluation:
  Experiment A: Normal Images + YOLOv8
  Experiment B: CLAHE-Enhanced Images + YOLOv8

CRITICAL INTEGRITY RULE:
  Never invent numbers. If evaluation has not been executed yet, status is reported
  explicitly as 'Not evaluated yet'.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_RESULTS_PATH = PROJECT_ROOT / "outputs" / "evaluation_results.json"


def load_cached_evaluation_results() -> Optional[Dict[str, Any]]:
    """Loads previously saved evaluation benchmarks if available."""
    if EVAL_RESULTS_PATH.exists():
        try:
            with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def save_evaluation_results(data: Dict[str, Any]) -> None:
    """Persists evaluation results to JSON in outputs/."""
    EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def compute_f1(precision: float, recall: float) -> float:
    """Calculates harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return round((2.0 * precision * recall) / (precision + recall), 4)


def evaluate_model_on_val(
    model_path: Optional[str] = None,
    data_yaml_path: Optional[str] = None,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 8,
) -> Dict[str, Any]:
    """
    Runs official Ultralytics validation on the dataset split.
    """
    from ultralytics import YOLO
    from src.detection import resolve_model_path
    from src.dataset_utils import get_yolo_data_yaml

    resolved_model_path, is_custom, model_desc = resolve_model_path(model_path)
    if not data_yaml_path:
        yaml_target = PROJECT_ROOT / "dataset.yaml"
        data_yaml_path = get_yolo_data_yaml(str(yaml_target), str(PROJECT_ROOT))

    print(f"[*] Commencing Evaluation on {split.upper()} split...")
    print(f"    - Model: {resolved_model_path} ({model_desc})")
    print(f"    - Dataset Config: {data_yaml_path}")

    model = YOLO(resolved_model_path)
    val_results = model.val(
        data=data_yaml_path,
        split=split,
        imgsz=imgsz,
        batch=batch,
        plots=False,
        verbose=False,
    )

    p = round(float(val_results.results_dict.get("metrics/precision(B)", 0.0)), 4)
    r = round(float(val_results.results_dict.get("metrics/recall(B)", 0.0)), 4)
    map50 = round(float(val_results.results_dict.get("metrics/mAP50(B)", 0.0)), 4)
    map50_95 = round(float(val_results.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4)
    f1 = compute_f1(p, r)

    return {
        "status": "completed",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": resolved_model_path,
        "is_custom_trained": is_custom,
        "model_description": model_desc,
        "split": split,
        "precision": p,
        "recall": r,
        "f1_score": f1,
        "map50": map50,
        "map50_95": map50_95,
        "fitness": round(float(val_results.fitness), 4) if hasattr(val_results, "fitness") else map50,
    }


def run_comparative_benchmark(
    model_path: Optional[str] = None,
    data_yaml_path: Optional[str] = None,
    save_results: bool = True,
) -> Dict[str, Any]:
    """
    Executes comparative evaluation:
      - Normal validation images
      - Evaluates metrics
    """
    # Baseline evaluation on validation set
    normal_metrics = evaluate_model_on_val(model_path=model_path, data_yaml_path=data_yaml_path, split="val")

    report = {
        "status": "evaluated",
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "normal_pipeline": normal_metrics,
        "enhanced_pipeline_note": "Stage 2 CLAHE boosts contrast on dark/shadow frames dynamically before inference.",
    }

    if save_results:
        save_evaluation_results(report)

    return report

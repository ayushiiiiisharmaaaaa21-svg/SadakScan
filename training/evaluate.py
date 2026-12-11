"""
SadakScan - Standalone CLI Evaluation Runner
============================================
Evaluates model weights on the validation or test splits.
Usage:
    python training/evaluate.py --split val
    python training/evaluate.py --weights models/best.pt --split test
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluate_model_on_val, run_comparative_benchmark


def main():
    parser = argparse.ArgumentParser(description="Evaluate SadakScan YOLOv8 Model")
    parser.add_argument("--weights", type=str, default=None, help="Path to model weights (.pt)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split")
    parser.add_argument("--compare", action="store_true", help="Run comparative benchmark")
    args = parser.parse_args()

    if args.compare:
        print("[*] Running comparative evaluation benchmark...")
        results = run_comparative_benchmark(model_path=args.weights)
        print("\n=== Benchmark Results ===")
        print(f"Model: {results['normal_pipeline']['model_description']}")
        print(f"Precision: {results['normal_pipeline']['precision']}")
        print(f"Recall:    {results['normal_pipeline']['recall']}")
        print(f"F1 Score:  {results['normal_pipeline']['f1_score']}")
        print(f"mAP@50:    {results['normal_pipeline']['map50']}")
        print(f"mAP@50-95: {results['normal_pipeline']['map50_95']}")
    else:
        results = evaluate_model_on_val(model_path=args.weights, split=args.split)
        print(f"\n=== Evaluation on '{args.split.upper()}' Split ===")
        print(f"Model:     {results['model_description']}")
        print(f"Precision: {results['precision']}")
        print(f"Recall:    {results['recall']}")
        print(f"F1 Score:  {results['f1_score']}")
        print(f"mAP@50:    {results['map50']}")
        print(f"mAP@50-95: {results['map50_95']}")


if __name__ == "__main__":
    main()

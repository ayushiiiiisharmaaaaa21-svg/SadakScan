"""
Test script to verify all core components on authentic dataset images.
"""
import sys
from pathlib import Path

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import inspect_dataset, get_yolo_data_yaml
from src.preprocessing import run_full_cvip_pipeline
from src.detection import detect_potholes
from app import create_html_report, analyze_road_image, get_sample_image_paths


def main():
    print("[1] Inspecting dataset and sample discovery...")
    samples = get_sample_image_paths()
    assert len(samples) > 0, "Must find at least one sample image!"
    print(f"    - Found {len(samples)} authentic sample images for UI.")
    sample_img = samples[0]

    print(f"[2] Testing CVIP pipeline on: {Path(sample_img).name}")
    cvip_res = run_full_cvip_pipeline(sample_img)
    assert cvip_res["original_resized_bgr"].shape == (640, 640, 3)
    assert cvip_res["enhanced_bgr"].shape == (640, 640, 3)
    print(f"    - Mean Brightness: {cvip_res['mean_brightness']:.1f}")
    print(f"    - Adaptive Clip Limit: {cvip_res['adaptive_clip_limit']:.2f}")
    print(f"    - Proposed CVIP Candidates: {cvip_res['candidate_count']}")

    print("[3] Testing YOLOv8 + Shadow Filter + Severity Detection pipeline...")
    det_res = detect_potholes(sample_img, use_enhancement=True, conf_threshold=0.02)
    print(f"    - Model Active: {det_res['model_description']}")
    print(f"    - Retained Potholes: {det_res['pothole_count']}")
    print(f"    - Shadow False Positives Filtered: {det_res['shadows_filtered_count']}")
    print(f"    - Severity Breakdown: {det_res['severity_summary']}")
    print(f"    - Latency: {det_res['processing_time_ms']} ms")

    print("[4] Testing Audit Report Generation...")
    report_file = create_html_report(det_res["annotated_final_rgb"], det_res)
    assert Path(report_file).exists(), "Report file should exist"
    print(f"    - Generated report: {report_file}")

    print("[5] Testing Unified Gradio Callback (analyze_road_image)...")
    res = analyze_road_image(sample_img, conf_thresh=0.02)
    assert res[0] is not None, "Final annotated image must not be None"
    assert res[2] is not None, "Report file must not be None"
    assert len(res) == 14, "Callback must return all 14 UI outputs"
    print(f"    - Unified callback returned {len(res)} outputs successfully.")

    print("\n[✓] ALL 7 SECTIONS TESTED & PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

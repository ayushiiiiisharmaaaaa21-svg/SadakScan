"""
SadakScan - Shadow-Resistant Pothole Detection System for Indian Roads
======================================================================
Interactive Gradio Web Application combining:
  1. Classical CVIP Preprocessing Pipeline (OpenCV: Gaussian Blur, LAB CLAHE, Canny, Otsu)
  2. Ultralytics YOLOv8 Pothole Detection
  3. Heuristic Shadow False-Positive Filtering (Edge Density & Texture Variation)
  4. Visual Severity Classification (Low, Medium, High Hazard Levels)
  5. Downloadable Municipal & Engineering HTML Inspection Audit Reports

Author: SadakScan Team
"""

import os
import sys
import time
import base64
import io
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import gradio as gr

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    stage1_preprocess,
    stage2_enhance,
    stage3_edge_detection,
    stage4_thresholding,
    load_image,
)
from src.shadow_filter import (
    DEFAULT_EDGE_DENSITY_THRESHOLD,
    DEFAULT_TEXTURE_VAR_THRESHOLD,
)
from src.severity import (
    DEFAULT_SEVERITY_LOW_THRESH,
    DEFAULT_SEVERITY_HIGH_THRESH,
)
from src.detection import detect_potholes, resolve_model_path


# ==============================================================================
# Helper Functions & Fast Sample Discovery
# ==============================================================================

def get_sample_image_paths() -> List[str]:
    """
    Rapidly locates authentic sample road images containing confirmed potholes and shadows.
    Optimized for instantaneous UI startup.
    """
    samples = []
    # Curated authentic images demonstrating potholes and shadow filtering
    preferred_names = [
        "indian_city_road_potholes.jpg",
        "signal-2025-06-26-111944_frame_00085_jpg.rf.2a1cd758664bab401ceda0d6e1bf4098.jpg",
        "20250503174629_0060_frame_00099_jpg.rf.855d9bbeef67a27686d68b7021dae156.jpg",
        "20250507080326_0060_frame_00011_jpg.rf.4b7810103c05b9320f00c39c635e0c70.jpg",
        "signal-2025-06-25-183557_frame_00093_jpg.rf.3e190286111413724f9a7a32ba77a689.jpg",
        "signal-2025-06-26-111944_002_frame_00060_jpg.rf.6fc20a9cb679ed0a75aca5816b47c30c.jpg",
    ]

    base_test_dir = PROJECT_ROOT / "archive (10)" / "BharatPotHole" / "BharatPotHole" / "test" / "images"
    for name in preferred_names:
        p = base_test_dir / name
        if p.exists():
            samples.append(str(p.resolve()))

    if len(samples) >= 4:
        return samples

    # Dynamic fallback if paths differ
    candidate_dirs = [
        PROJECT_ROOT / "archive (10)" / "BharatPotHole" / "BharatPotHole" / "test",
        PROJECT_ROOT / "archive (10)" / "BharatPotHole" / "BharatPotHole" / "valid",
        PROJECT_ROOT / "dataset" / "test",
    ]

    for d in candidate_dirs:
        img_dir = d / "images"
        lbl_dir = d / "labels"
        if img_dir.exists() and lbl_dir.exists():
            for lbl_file in lbl_dir.glob("*.txt"):
                if lbl_file.stat().st_size > 20:
                    img_file = img_dir / (lbl_file.stem + ".jpg")
                    if img_file.exists() and str(img_file.resolve()) not in samples:
                        samples.append(str(img_file.resolve()))
                        if len(samples) >= 6:
                            return samples

    return samples


def create_html_report(
    annotated_rgb: np.ndarray,
    results_dict: Dict[str, Any],
    original_filename: str = "road_inspection.jpg",
) -> str:
    """
    Generates a standalone, professional HTML report and saves it to outputs/reports/.
    Returns the file path for instant download.
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_filename = f"sadakscan_report_{timestamp}.html"
    report_dir = PROJECT_ROOT / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / report_filename

    # Encode annotated image to Base64 for embedding in standalone HTML
    pil_img = Image.fromarray(annotated_rgb)
    buffered = io.BytesIO()
    pil_img.save(buffered, format="JPEG", quality=90)
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    retained = results_dict.get("retained_detections", [])
    rejected = results_dict.get("rejected_detections", [])

    # Build detections table rows
    table_rows = []
    for idx, det in enumerate(retained, 1):
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
        sev = det.get("severity", "LOW")
        conf = det.get("confidence", 0.0)
        area_pct = det.get("area_percentage", 0.0)
        ed = det.get("edge_density", 0.0)
        tv = det.get("texture_variation", 0.0)
        badge_color = "#10b981" if sev == "LOW" else "#f59e0b" if sev == "MEDIUM" else "#ef4444"

        table_rows.append(f"""
        <tr>
            <td><strong>#{idx}</strong></td>
            <td>[{x1}, {y1}, {x2}, {y2}]</td>
            <td>{conf:.3f}</td>
            <td><span style="background-color: {badge_color}; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold;">{sev}</span></td>
            <td>{area_pct:.2f}%</td>
            <td>{ed:.4f}</td>
            <td>{tv:.1f}</td>
            <td style="color: #059669; font-weight: bold;">RETAINED (Pothole)</td>
            <td style="font-size: 0.85em;">{det.get('reason', '')}</td>
        </tr>
        """)

    for idx, det in enumerate(rejected, len(retained) + 1):
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
        conf = det.get("confidence", 0.0)
        ed = det.get("edge_density", 0.0)
        tv = det.get("texture_variation", 0.0)

        table_rows.append(f"""
        <tr style="background-color: #f1f5f9; color: #64748b;">
            <td><strong>#{idx}</strong></td>
            <td>[{x1}, {y1}, {x2}, {y2}]</td>
            <td>{conf:.3f}</td>
            <td><span style="background-color: #94a3b8; color: white; padding: 3px 8px; border-radius: 4px;">FILTERED</span></td>
            <td>-</td>
            <td>{ed:.4f}</td>
            <td>{tv:.1f}</td>
            <td style="color: #d97706; font-weight: bold;">FLAGGED SHADOW FP</td>
            <td style="font-size: 0.85em;">{det.get('reason', '')}</td>
        </tr>
        """)

    if not table_rows:
        rows_html = """
        <tr>
            <td colspan='9' style='text-align: center; padding: 24px; color: #047857; background-color: #ecfdf5;'>
                <strong style='font-size: 15px;'>✅ Road Surface Inspection Status: CLEAR</strong><br>
                <div style='font-size: 13px; color: #065f46; margin-top: 6px;'>
                    No pothole hazards or shadow false positives were identified at the applied detection confidence threshold.
                    The surveyed road segment is evaluated as clear of significant driving hazard cavities.
                </div>
            </td>
        </tr>
        """
    else:
        rows_html = "".join(table_rows)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>SadakScan Pothole Inspection Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background-color: #f8fafc; color: #1e293b; margin: 0; padding: 24px; }}
        .container {{ max-width: 1000px; margin: 0 auto; background: #ffffff; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); padding: 32px; border: 1px solid #e2e8f0; }}
        .header {{ border-bottom: 2px solid #2563eb; padding-bottom: 16px; margin-bottom: 24px; }}
        .title {{ color: #0f172a; margin: 0; font-size: 26px; }}
        .subtitle {{ color: #2563eb; font-size: 14px; font-weight: 600; text-transform: uppercase; margin-top: 4px; }}
        .meta-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; background: #f1f5f9; padding: 16px; border-radius: 8px; }}
        .meta-item {{ font-size: 13px; }}
        .meta-label {{ color: #64748b; font-weight: 500; display: block; }}
        .meta-value {{ color: #0f172a; font-weight: 700; font-size: 16px; margin-top: 2px; }}
        .image-box {{ text-align: center; margin-bottom: 28px; background: #0f172a; padding: 12px; border-radius: 8px; }}
        .image-box img {{ max-width: 100%; height: auto; border-radius: 4px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px; }}
        th {{ background: #0f172a; color: white; text-align: left; padding: 10px 12px; font-weight: 600; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; }}
        .disclaimer {{ margin-top: 28px; padding: 12px 16px; background-color: #fffbeb; border-left: 4px solid #f59e0b; font-size: 12px; color: #92400e; border-radius: 4px; }}
        .footer {{ margin-top: 24px; text-align: center; color: #94a3b8; font-size: 12px; border-top: 1px solid #f1f5f9; padding-top: 12px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1 class="title">🛣️ SadakScan Road Inspection Audit</h1>
            <div class="subtitle">Shadow-Resistant Pothole Detection System for Indian Roads</div>
        </div>

        <div class="meta-grid">
            <div class="meta-item">
                <span class="meta-label">Inspection Date:</span>
                <span class="meta-value">{time.strftime("%d %b %Y, %H:%M")}</span>
            </div>
            <div class="meta-item">
                <span class="meta-label">Potholes Detected:</span>
                <span class="meta-value" style="color: #ef4444;">{results_dict.get('pothole_count', 0)}</span>
            </div>
            <div class="meta-item">
                <span class="meta-label">Shadows Filtered:</span>
                <span class="meta-value" style="color: #d97706;">{results_dict.get('shadows_filtered_count', 0)}</span>
            </div>
            <div class="meta-item">
                <span class="meta-label">Inference Latency:</span>
                <span class="meta-value">{results_dict.get('processing_time_ms', 0)} ms</span>
            </div>
        </div>

        <div class="image-box">
            <img src="data:image/jpeg;base64,{img_b64}" alt="Annotated Pothole Inspection">
        </div>

        <h3>📋 Detailed Defect & Shadow Decision Ledger</h3>
        <table>
            <thead>
                <tr>
                    <th>ID</th>
                    <th>Bounding Box</th>
                    <th>Confidence</th>
                    <th>Severity</th>
                    <th>Area %</th>
                    <th>Edge Density</th>
                    <th>Texture Var</th>
                    <th>Decision</th>
                    <th>Heuristic Rationale</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>

        <div class="disclaimer">
            <strong>Engineering Disclaimer:</strong> Pothole severity classification is based on 2D perspective bounding-box area relative to image frame size. It serves as a visual surface severity estimate and does not constitute a physical 3D volumetric or depth measurement.
        </div>

        <div class="footer">
            SadakScan Research Prototype • Developed for Indian Road Infrastructure Monitoring
        </div>
    </div>
</body>
</html>"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return str(report_path)


# ==============================================================================
# Unified Pipeline Execution Callback
# ==============================================================================

def analyze_road_image(
    image_input: Union[None, str, np.ndarray, Image.Image],
    conf_thresh: float = 0.025,
):
    """
    Executes the entire SadakScan end-to-end pipeline in one cohesive run:
      1. Classical CVIP Preprocessing & LAB CLAHE Enhancement
      2. YOLOv8 Pothole Detection (using models/best.pt)
      3. Heuristic Shadow False-Positive Filtering (Edge Density & Texture Variance)
      4. Visual Severity Classification (Low, Medium, High)
      5. Final Annotated Visualizations & Downloadable Audit Report
    """
    if image_input is None:
        empty_msg = "<div style='padding: 16px; color: #64748b; font-style: italic;'>Please upload a road image or click one of the authentic examples below to start analysis.</div>"
        return (
            None,        # Final annotated image
            empty_msg,   # KPI summary cards HTML
            None,        # Downloadable report file
            None,        # Original resized image
            None,        # Enhanced image
            empty_msg,   # Preprocessing metrics card HTML
            None,        # Grayscale
            None,        # Blurred
            None,        # Canny edges
            None,        # Otsu mask
            None,        # Raw YOLO detections image
            empty_msg,   # Shadow filtering results HTML
            empty_msg,   # Severity breakdown HTML
            [],          # Ledger table rows
        )

    try:
        # Load and validate image input
        raw_bgr = load_image(image_input)

        # ----------------------------------------------------------------------
        # 1. Classical CVIP Preprocessing Stages
        # ----------------------------------------------------------------------
        resized_bgr, gray, blurred = stage1_preprocess(raw_bgr, target_size=(640, 640))
        enhanced_bgr, stretched_gray, mean_bright, adaptive_clip = stage2_enhance(
            resized_bgr, blurred, base_clip_limit=2.0
        )
        canny_edges = stage3_edge_detection(blurred, sigma=0.33)
        otsu_th, morphed_mask = stage4_thresholding(blurred, kernel_size=5)

        # Convert intermediate CVIP stages to RGB for Gradio display
        orig_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        blur_rgb = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
        canny_rgb = cv2.cvtColor(canny_edges, cv2.COLOR_GRAY2RGB)
        otsu_rgb = cv2.cvtColor(morphed_mask, cv2.COLOR_GRAY2RGB)

        # ----------------------------------------------------------------------
        # 2. YOLOv8 Detection + Shadow Filtering + Severity Classification
        # ----------------------------------------------------------------------
        det_results = detect_potholes(
            image_input=raw_bgr,
            use_enhancement=True,
            conf_threshold=float(conf_thresh),
            iou_threshold=0.45,
            enable_shadow_filter=True,
            edge_density_thresh=DEFAULT_EDGE_DENSITY_THRESHOLD,
            texture_var_thresh=DEFAULT_TEXTURE_VAR_THRESHOLD,
            sev_low_thresh=DEFAULT_SEVERITY_LOW_THRESH,
            sev_high_thresh=DEFAULT_SEVERITY_HIGH_THRESH,
        )

        final_annotated_rgb = det_results["annotated_final_rgb"]
        raw_annotated_rgb = det_results["annotated_raw_rgb"]
        p_count = det_results["pothole_count"]
        raw_count = det_results["raw_detection_count"]
        s_count = det_results["shadows_filtered_count"]
        sev_counts = det_results["severity_summary"]
        latency = det_results["processing_time_ms"]
        model_desc = det_results["model_description"]

        # ----------------------------------------------------------------------
        # 3. Generate Standalone Inspection Audit Report (.html)
        # ----------------------------------------------------------------------
        report_file = create_html_report(final_annotated_rgb, det_results)

        # ----------------------------------------------------------------------
        # 4. Format Output Cards and HTML Displays
        # ----------------------------------------------------------------------

        # KPI Summary Cards HTML
        kpi_metrics_html = f"""
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px; margin-bottom: 8px;">
            <div style="background: #0f172a; border: 1px solid #1e3a8a; border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: #93c5fd; font-size: 11px; font-weight: 600; text-transform: uppercase;">Confirmed Potholes</div>
                <div style="color: #ffffff; font-size: 26px; font-weight: 800; margin-top: 2px;">{p_count}</div>
            </div>
            <div style="background: #0f172a; border: 1px solid #b45309; border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: #fde68a; font-size: 11px; font-weight: 600; text-transform: uppercase;">Shadows Filtered</div>
                <div style="color: #f59e0b; font-size: 26px; font-weight: 800; margin-top: 2px;">{s_count}</div>
            </div>
            <div style="background: #0f172a; border: 1px solid #065f46; border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: #a7f3d0; font-size: 11px; font-weight: 600; text-transform: uppercase;">🟢 Low Severity</div>
                <div style="color: #10b981; font-size: 26px; font-weight: 800; margin-top: 2px;">{sev_counts.get('LOW', 0)}</div>
            </div>
            <div style="background: #0f172a; border: 1px solid #9a3412; border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: #fed7aa; font-size: 11px; font-weight: 600; text-transform: uppercase;">🟠 Medium Severity</div>
                <div style="color: #f97316; font-size: 26px; font-weight: 800; margin-top: 2px;">{sev_counts.get('MEDIUM', 0)}</div>
            </div>
            <div style="background: #0f172a; border: 1px solid #991b1b; border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: #fecaca; font-size: 11px; font-weight: 600; text-transform: uppercase;">🔴 High Severity</div>
                <div style="color: #ef4444; font-size: 26px; font-weight: 800; margin-top: 2px;">{sev_counts.get('HIGH', 0)}</div>
            </div>
            <div style="background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; text-align: center;">
                <div style="color: #cbd5e1; font-size: 11px; font-weight: 600; text-transform: uppercase;">Latency</div>
                <div style="color: #38bdf8; font-size: 26px; font-weight: 800; margin-top: 2px;">{latency:.0f}<span style="font-size: 13px; font-weight: 500;">ms</span></div>
            </div>
        </div>
        """

        # Preprocessing Info HTML
        prep_info_html = f"""
        <div style="background: #0f172a; border: 1px solid #1e3a8a; border-radius: 8px; padding: 14px; margin-bottom: 12px; font-size: 13px; color: #e2e8f0;">
            <div style="font-weight: 700; color: #60a5fa; margin-bottom: 6px;">🔬 CVIP Preprocessing Metrics:</div>
            <ul style="margin: 0; padding-left: 18px; line-height: 1.6;">
                <li><strong>Mean Frame Luminance:</strong> <code>{mean_bright:.1f} / 255</code></li>
                <li><strong>Adaptive LAB CLAHE Clip Limit:</strong> <code>{adaptive_clip:.2f}</code> (Scaled automatically for dark/shadow road regions)</li>
                <li><strong>High-Frequency Noise Filter:</strong> 5×5 Gaussian Blur (σ = 1.2)</li>
                <li><strong>Standardized Input Geometry:</strong> 640 × 640 pixels (INTER_AREA)</li>
            </ul>
        </div>
        """

        # Shadow Filtering Status HTML
        shadow_status_html = f"""
        <div style="background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 14px; margin-bottom: 12px; font-size: 13px; color: #e2e8f0;">
            <div style="font-weight: 700; color: #fbbf24; margin-bottom: 6px;">🛡️ Heuristic Shadow Filtering Summary:</div>
            <div style="margin-bottom: 6px;">Analyzed <strong>{raw_count}</strong> raw YOLO candidates: <strong>{p_count}</strong> confirmed potholes retained, <strong>{s_count}</strong> shadow false positives filtered.</div>
            <div style="font-size: 12px; color: #94a3b8;">
                <strong>Dual Physics Heuristics:</strong> Flagged as shadow only if <em>Edge Density &lt; {DEFAULT_EDGE_DENSITY_THRESHOLD}</em> (lacks fractured rim) <strong>AND</strong> <em>Texture Variance &lt; {DEFAULT_TEXTURE_VAR_THRESHOLD}</em> (smooth asphalt surface).
            </div>
        </div>
        """

        # Severity Breakdown HTML
        severity_info_html = f"""
        <div style="background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 14px; margin-bottom: 12px; font-size: 13px; color: #e2e8f0;">
            <div style="font-weight: 700; color: #38bdf8; margin-bottom: 6px;">📊 Visual Severity Classification:</div>
            <div style="display: flex; gap: 16px; flex-wrap: wrap;">
                <div>🟢 <strong>LOW:</strong> Area &lt; {DEFAULT_SEVERITY_LOW_THRESH}% (Count: {sev_counts.get('LOW', 0)})</div>
                <div>🟠 <strong>MEDIUM:</strong> Area {DEFAULT_SEVERITY_LOW_THRESH}% - {DEFAULT_SEVERITY_HIGH_THRESH}% (Count: {sev_counts.get('MEDIUM', 0)})</div>
                <div>🔴 <strong>HIGH:</strong> Area &gt; {DEFAULT_SEVERITY_HIGH_THRESH}% (Count: {sev_counts.get('HIGH', 0)})</div>
            </div>
            <div style="font-size: 11px; color: #94a3b8; margin-top: 6px;">
                <em>*Note: Severity is based on 2D perspective lane footprint proxy; does not measure 3D volumetric depth.</em>
            </div>
        </div>
        """

        # Table rows for ledger
        table_rows = []
        for idx, det in enumerate(det_results["retained_detections"], 1):
            table_rows.append([
                f"#{idx}",
                str(det["bbox"]),
                f"{det['confidence']:.2f}",
                det.get("severity", "LOW"),
                f"{det.get('area_percentage', 0.0):.2f}%",
                f"{det.get('edge_density', 0.0):.4f}",
                f"{det.get('texture_variation', 0.0):.1f}",
                "RETAINED",
                det.get("reason", ""),
            ])
        for idx, det in enumerate(det_results["rejected_detections"], len(det_results["retained_detections"]) + 1):
            table_rows.append([
                f"#{idx}",
                str(det["bbox"]),
                f"{det['confidence']:.2f}",
                "FILTERED",
                "-",
                f"{det.get('edge_density', 0.0):.4f}",
                f"{det.get('texture_variation', 0.0):.1f}",
                "SHADOW FP",
                det.get("reason", ""),
            ])

        # Ensure ledger is never an empty blank widget if no detections met threshold
        if not table_rows:
            table_rows = [[
                "ℹ️",
                "[N/A]",
                f"< {float(conf_thresh):.3f}",
                "CLEAR",
                "0.00%",
                "-",
                "-",
                "NO DEFECTS",
                f"No road defects or shadows met confidence threshold (conf < {float(conf_thresh):.3f}). Adjust slider to 0.015 - 0.03 to detect faint cavities.",
            ]]

        # Guidance alert if 0 detections occurred
        if p_count == 0 and s_count == 0:
            kpi_metrics_html += f"""
            <div style="background: #0f172a; border-left: 4px solid #38bdf8; border-radius: 6px; padding: 10px 14px; margin-top: 10px; font-size: 13px; color: #94a3b8;">
                ℹ️ <strong>0 Potholes Detected at confidence {float(conf_thresh):.3f}:</strong> The road surface is clear of high-confidence hazards. If this frame contains subtle or distant potholes, try setting the <strong>Confidence Slider to 0.015 - 0.03</strong> and re-analyzing.
            </div>
            """

        return (
            final_annotated_rgb,
            kpi_metrics_html,
            report_file,
            orig_rgb,
            enhanced_rgb,
            prep_info_html,
            gray_rgb,
            blur_rgb,
            canny_rgb,
            otsu_rgb,
            raw_annotated_rgb,
            shadow_status_html,
            severity_info_html,
            table_rows,
        )

    except Exception as e:
        error_html = f"<div style='padding: 16px; color: #ef4444; background: #450a0a; border-radius: 8px;'><strong>Error:</strong> {str(e)}</div>"
        return (
            None,
            error_html,
            None,
            None,
            None,
            error_html,
            None,
            None,
            None,
            None,
            None,
            error_html,
            error_html,
            [],
        )


# ==============================================================================
# Gradio UI Construction
# ==============================================================================

CUSTOM_CSS = """
/* App Header Banner */
.app-header {
    background: linear-gradient(135deg, #090d16 0%, #0f172a 40%, #1e3a8a 100%) !important;
    color: #ffffff !important;
    padding: 22px 28px !important;
    border-radius: 10px !important;
    margin-bottom: 16px !important;
    border: 1px solid #1e3a8a !important;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.4) !important;
}
.app-header h1 {
    color: #ffffff !important;
    font-size: 26px !important;
    font-weight: 800 !important;
    margin: 0 0 4px 0 !important;
    letter-spacing: 0.5px !important;
}
.app-header p {
    color: #93c5fd !important;
    font-size: 14px !important;
    margin: 0 !important;
}

/* Ensure Dataframe / Table Headers have crisp, clear white text */
.dataframe th, table th, [role="columnheader"] {
    background-color: #0f172a !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Primary action buttons */
button.primary, button[variant="primary"] {
    background-color: #2563eb !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: none !important;
}
button.primary:hover, button[variant="primary"]:hover {
    background-color: #1d4ed8 !important;
}
"""

def build_app() -> gr.Blocks:
    """Builds the clean, simplified Gradio interface for SadakScan."""
    sample_images = get_sample_image_paths()
    _, is_custom, model_status_str = resolve_model_path()

    with gr.Blocks(title="SadakScan - Pothole Detection System") as demo:
        # Title Banner
        gr.HTML("""
        <div class="app-header">
            <h1>🛣️ SADAKSCAN</h1>
            <p>Shadow-Resistant Pothole Detection System for Indian Roads • Computer Vision & YOLOv8</p>
        </div>
        """)

        with gr.Tabs():
            # ==================================================================
            # TAB 1: HOME (Project Overview & Methodology)
            # ==================================================================
            with gr.Tab("🏠 Home"):
                gr.Markdown(f"""
### 🎯 Project Overview
Indian roads present severe challenges for autonomous driving and municipal road survey cameras:
- **Intense Tropical Sunlight & Dense Cast Shadows:** Overhead trees, flyovers, and vehicles cast high-contrast dark patches on asphalt that conventional object detectors routinely mistake for potholes (**Shadow False Positives**).
- **Low-Contrast Pothole Cavities:** Potholes located inside shaded or underexposed road regions are often completely missed by standard visual models (**False Negatives**).

**SadakScan** overcomes both failure modes by coupling **Classical Computer Vision Image Processing (CVIP)** with an **Ultralytics YOLOv8 Deep Learning Detector** and a **Physics-Based Heuristic Shadow Filter**.

---

### ⚙️ The 4-Stage Methodology

| Stage | Engineering Technique | Purpose & Parameters |
| :--- | :--- | :--- |
| **1. CVIP Preprocessing** | 5×5 Gaussian Blur ($\\sigma=1.2$) & Resizing | Standardizes input to 640×640; suppresses sensor grain and asphalt surface noise. |
| **2. Adaptive LAB CLAHE** | Luminance-scaled Contrast Enhancement | Evaluates frame brightness; adaptively scales CLAHE clip limit (up to 5.0×) in LAB space to recover dark cavity details without blowing out sunlight. |
| **3. YOLOv8 Detection** | Deep Convolutional Object Detector | Fine-tuned on authentic Indian road dashcam imagery to locate road defect bounding boxes with high confidence. |
| **4. Heuristic Shadow Filter** | Dual-threshold Physics Rejection | Rejects detections having **Edge Density &lt; 0.04** (lacks jagged rim fracture) **AND** **Texture Variance &lt; 12.0** (smooth asphalt surface). |
| **5. Severity Classification** | Lane Surface Area Footprint Proxy | **LOW (&lt; 1.2% area)** • **MEDIUM (1.2% - 3.8% area)** • **HIGH (&gt; 3.8% area)**. |

---

### 🛠️ Active System Status & Architecture
- **Active Model Weights:** `{model_status_str}`
- **Weights Verified:** `{'✅ Available (models/best.pt)' if is_custom else '⚠️ Pretrained YOLOv8n fallback (place custom best.pt in models/)'}`
- **Core Pipeline:** OpenCV + Ultralytics YOLOv8 + PyTorch + Gradio
                """)

            # ==================================================================
            # TAB 2: POTHOLE DETECTION & ROAD INSPECTION PIPELINE
            # ==================================================================
            with gr.Tab("🛣️ Pothole Detection & Analysis"):
                with gr.Row():
                    # ----------------------------------------------------------
                    # Section 2: Image Upload & Controls
                    # ----------------------------------------------------------
                    with gr.Column(scale=1):
                        gr.Markdown("### 📷 1. Upload Road Image")
                        image_input = gr.Image(type="pil", label="Road Image Input")

                        if sample_images:
                            gr.Examples(
                                examples=sample_images,
                                inputs=image_input,
                                label="Click to Test Authentic Indian Road Samples",
                            )

                        with gr.Row():
                            analyze_btn = gr.Button("🔍 Run SadakScan Analysis", variant="primary")
                            clear_btn = gr.Button("🗑️ Clear", variant="secondary")

                        with gr.Accordion("⚙️ Detection Sensitivity Controls", open=False):
                            conf_slider = gr.Slider(
                                minimum=0.01,
                                maximum=0.30,
                                value=0.025,
                                step=0.005,
                                label="YOLOv8 Detection Confidence Threshold",
                                info="Default: 0.025 (Set to 0.015 - 0.05 for authentic Indian road conditions)",
                            )

                        gr.Markdown(f"""
<div style="background: #0f172a; border: 1px solid #1e3a8a; border-radius: 6px; padding: 10px; font-size: 12px; color: #94a3b8; margin-top: 10px;">
    <strong>Active Model:</strong> <code>{'models/best.pt' if is_custom else 'yolov8n.pt'}</code><br>
    <strong>Status:</strong> {'✅ Fine-tuned pothole weights active' if is_custom else '⚠️ Base weights active'}
</div>
                        """)

                    # ----------------------------------------------------------
                    # Results Panels (Sections 3, 4, 5, 6, 7)
                    # ----------------------------------------------------------
                    with gr.Column(scale=2):
                        with gr.Tabs():
                            # --------------------------------------------------
                            # Section 7: Final Results & Report (Default View)
                            # --------------------------------------------------
                            with gr.Tab("🏁 Final Results"):
                                kpi_output = gr.HTML(
                                    value="<div style='padding: 14px; color: #64748b; font-style: italic;'>Upload a road image and click 'Run SadakScan Analysis' to inspect results.</div>"
                                )
                                final_img_output = gr.Image(
                                    label="Final Annotated Road Inspection (Color-Coded Severity & Shadow FP Flags)",
                                    type="numpy",
                                )
                                gr.Markdown("#### 📥 Download Municipal & Engineering Inspection Audit Report")
                                report_file_output = gr.File(label="Download HTML Audit Report")

                            # --------------------------------------------------
                            # Section 3: Preprocessing (Original vs Enhanced)
                            # --------------------------------------------------
                            with gr.Tab("🔬 Preprocessing"):
                                prep_info_box = gr.HTML(
                                    value="<div style='padding: 10px; color: #64748b;'>Upload an image to inspect adaptive preprocessing.</div>"
                                )
                                with gr.Row():
                                    orig_img_output = gr.Image(label="Original Resized Image (640×640)", type="numpy")
                                    enh_img_output = gr.Image(label="Adaptive CLAHE Enhanced (LAB Space)", type="numpy")

                                with gr.Accordion("🔎 View Intermediate CVIP Classical Stages (OpenCV)", open=False):
                                    with gr.Row():
                                        gray_img_output = gr.Image(label="Stage 1B: Grayscale", type="numpy")
                                        blur_img_output = gr.Image(label="Stage 1C: 5×5 Gaussian Blur", type="numpy")
                                    with gr.Row():
                                        canny_img_output = gr.Image(label="Stage 3: Adaptive Canny Edges", type="numpy")
                                        otsu_img_output = gr.Image(label="Stage 4: Otsu & Morphology Mask", type="numpy")

                            # --------------------------------------------------
                            # Section 4: Pothole Detection
                            # --------------------------------------------------
                            with gr.Tab("🎯 YOLOv8 Detection"):
                                gr.Markdown("### Raw YOLOv8 Deep Learning Detections (Pre-Filter)")
                                with gr.Row():
                                    raw_img_output = gr.Image(label="Raw YOLOv8 Candidate Detections", type="numpy")

                            # --------------------------------------------------
                            # Section 5: Shadow Filtering
                            # --------------------------------------------------
                            with gr.Tab("🛡️ Shadow Filtering"):
                                shadow_status_box = gr.HTML(
                                    value="<div style='padding: 10px; color: #64748b;'>Upload an image to inspect shadow filtering.</div>"
                                )
                                gr.Markdown("""
#### 📐 Shadow Rejection Heuristic Logic:
- **Edge Density Cutoff:** `< 0.04` (Smooth shadow surfaces lack high-frequency asphalt cracks and jagged cavity rim edges).
- **Texture Variance Cutoff:** `< 12.0` (Shadows preserve uniform road asphalt standard deviation without rough surface aggregate variation).
- **Decision:** A candidate box is flagged and filtered as **Shadow False Positive** if and only if **BOTH** criteria are satisfied.
                                """)

                            # --------------------------------------------------
                            # Section 6: Severity Analysis & Full Ledger
                            # --------------------------------------------------
                            with gr.Tab("📊 Severity Analysis"):
                                sev_status_box = gr.HTML(
                                    value="<div style='padding: 10px; color: #64748b;'>Upload an image to inspect severity analysis.</div>"
                                )
                                ledger_table_output = gr.Dataframe(
                                    headers=[
                                        "ID",
                                        "Bounding Box",
                                        "Confidence",
                                        "Severity",
                                        "Area %",
                                        "Edge Density",
                                        "Texture Var",
                                        "Decision",
                                        "Heuristic Rationale",
                                    ],
                                    label="Complete Detection & Shadow Ledger Table",
                                )

                # Button event bindings
                analyze_btn.click(
                    fn=analyze_road_image,
                    inputs=[image_input, conf_slider],
                    outputs=[
                        final_img_output,
                        kpi_output,
                        report_file_output,
                        orig_img_output,
                        enh_img_output,
                        prep_info_box,
                        gray_img_output,
                        blur_img_output,
                        canny_img_output,
                        otsu_img_output,
                        raw_img_output,
                        shadow_status_box,
                        sev_status_box,
                        ledger_table_output,
                    ],
                )

                def clear_all():
                    empty = "<div style='padding: 14px; color: #64748b; font-style: italic;'>Upload a road image and click 'Run SadakScan Analysis' to inspect results.</div>"
                    return (
                        None, None, empty, None, None, None, empty,
                        None, None, None, None, None, empty, empty, [],
                    )

                clear_btn.click(
                    fn=clear_all,
                    inputs=[],
                    outputs=[
                        image_input,
                        final_img_output,
                        kpi_output,
                        report_file_output,
                        orig_img_output,
                        enh_img_output,
                        prep_info_box,
                        gray_img_output,
                        blur_img_output,
                        canny_img_output,
                        otsu_img_output,
                        raw_img_output,
                        shadow_status_box,
                        sev_status_box,
                        ledger_table_output,
                    ],
                )

    return demo


def find_available_port(preferred_port: int = 7860, max_attempts: int = 30) -> int:
    """Finds an open TCP port starting from preferred_port to avoid port conflicts."""
    import socket
    for port in range(preferred_port, preferred_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred_port


if __name__ == "__main__":
    app = build_app()
    active_port = find_available_port(7860)
    print(f"[*] Starting SadakScan Web Application on http://127.0.0.1:{active_port}")
    app.launch(
        server_name="127.0.0.1",
        server_port=active_port,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )

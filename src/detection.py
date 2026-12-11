"""
SadakScan - Pothole Detection & Integrated Vision Pipeline
==========================================================
Brings together:
  1. Image loading & optional Stage 2 CLAHE enhancement
  2. Ultralytics YOLOv8 object detection
  3. Heuristic shadow detection and filtering
  4. Pothole visual severity classification
  5. Multi-layer annotation rendering (Raw vs Shadow-Filtered)

Author: SadakScan Team
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image

from src.preprocessing import stage1_preprocess, stage2_enhance, load_image
from src.shadow_filter import (
    filter_detections_by_shadow,
    DEFAULT_EDGE_DENSITY_THRESHOLD,
    DEFAULT_TEXTURE_VAR_THRESHOLD,
)
from src.severity import (
    classify_detections_severity,
    summarize_severity_counts,
    DEFAULT_SEVERITY_LOW_THRESH,
    DEFAULT_SEVERITY_HIGH_THRESH,
    SEVERITY_COLORS,
)

# Global model cache to avoid reloading weights on every image
_MODEL_CACHE: Dict[str, Any] = {}


def resolve_model_path(preferred_path: Optional[str] = None) -> Tuple[str, bool, str]:
    """
    Finds the best available model weights.
    Order of preference:
      1. Explicitly provided path if valid
      2. 'models/best.pt' (custom fine-tuned model)
      3. 'runs/detect/train/weights/best.pt'
      4. 'yolov8n.pt' (base pretrained model - fallback)
    Returns: (path, is_custom_trained, description)
    """
    if preferred_path and Path(preferred_path).exists():
        is_custom = "yolov8n.pt" not in str(preferred_path).lower()
        desc = "User-specified custom fine-tuned model" if is_custom else "Base YOLOv8n pretrained weights"
        return str(Path(preferred_path).resolve()), is_custom, desc

    # Check project models/best.pt
    custom_model = Path("models/best.pt").resolve()
    if custom_model.exists() and custom_model.stat().st_size > 1000:
        return str(custom_model), True, "SadakScan fine-tuned YOLOv8 model (models/best.pt)"

    # Check ultralytics default run weights
    run_best = Path("runs/detect/train/weights/best.pt").resolve()
    if run_best.exists() and run_best.stat().st_size > 1000:
        return str(run_best), True, "SadakScan fine-tuned YOLOv8 model (runs/detect/.../best.pt)"

    # Fallback to yolov8n.pt
    return "yolov8n.pt", False, "Base YOLOv8n pretrained weights (Initial fallback prior to training)"


def get_yolo_model(model_path: Optional[str] = None):
    """
    Loads YOLOv8 model from cache or initializes it.
    """
    from ultralytics import YOLO

    resolved_path, is_custom, desc = resolve_model_path(model_path)
    if resolved_path not in _MODEL_CACHE:
        _MODEL_CACHE[resolved_path] = {
            "model": YOLO(resolved_path),
            "is_custom": is_custom,
            "description": desc,
            "path": resolved_path,
        }
    return _MODEL_CACHE[resolved_path]


def draw_detection_annotations(
    canvas_bgr: np.ndarray,
    retained_detections: List[Dict[str, Any]],
    rejected_detections: List[Dict[str, Any]],
    show_rejected: bool = True,
) -> np.ndarray:
    """
    Renders high-contrast bounding boxes, severity labels, and shadow flags.
    - Retained Potholes: Color-coded by severity (Green=Low, Orange=Medium, Red=High).
    - Rejected Shadows: Dashed gray boxes with '[SHADOW FP]' label.
    """
    annotated = canvas_bgr.copy()
    h, w = annotated.shape[:2]

    # Draw rejected shadows first (in gray / dashed style)
    if show_rejected:
        for det in rejected_detections:
            x1, y1, x2, y2 = det["bbox"]
            x1 = max(0, min(int(round(x1)), w - 1))
            y1 = max(0, min(int(round(y1)), h - 1))
            x2 = max(0, min(int(round(x2)), w))
            y2 = max(0, min(int(round(y2)), h))
            color = (130, 130, 130)  # Neutral Gray

            # Draw dashed-like rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_4)

            label = f"[SHADOW FP] E:{det.get('edge_density', 0.0):.3f} T:{det.get('texture_variation', 0.0):.1f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)

            ty = max(y1 - 6, lh + 6)
            rx2 = min(w - 1, x1 + lw + 4)
            cv2.rectangle(annotated, (x1, max(0, ty - lh - 4)), (rx2, min(h - 1, ty + 2)), (50, 50, 50), -1)
            cv2.putText(annotated, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    # Draw retained potholes
    for det in retained_detections:
        x1, y1, x2, y2 = det["bbox"]
        x1 = max(0, min(int(round(x1)), w - 1))
        y1 = max(0, min(int(round(y1)), h - 1))
        x2 = max(0, min(int(round(x2)), w))
        y2 = max(0, min(int(round(y2)), h))
        sev = det.get("severity", "MEDIUM")
        color = SEVERITY_COLORS.get(sev, (0, 200, 255))
        conf = det.get("confidence", 0.0)
        area_pct = det.get("area_percentage", 0.0)

        # Bold box around pothole
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)

        # Label: Pothole | Severity | Conf | Area%
        label = f"POTHOLE ({sev}) {conf:.2f} | {area_pct:.1f}%"
        (lw, lh), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)

        ty = max(y1 - 6, lh + 6)
        rx2 = min(w - 1, x1 + lw + 6)
        cv2.rectangle(annotated, (x1, max(0, ty - lh - 5)), (rx2, min(h - 1, ty + base)), color, -1)
        # Use dark text on light color or white text on darker color
        text_color = (0, 0, 0) if sev == "LOW" else (255, 255, 255)
        cv2.putText(annotated, label, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, text_color, 1, cv2.LINE_AA)

    return annotated


def draw_raw_detections(
    canvas_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
) -> np.ndarray:
    """
    Renders un-filtered raw YOLOv8 detections (cyan outline with confidence).
    """
    annotated = canvas_bgr.copy()
    h, w = annotated.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        x1 = max(0, min(int(round(x1)), w - 1))
        y1 = max(0, min(int(round(y1)), h - 1))
        x2 = max(0, min(int(round(x2)), w))
        y2 = max(0, min(int(round(y2)), h))
        conf = det.get("confidence", 0.0)
        cls_name = det.get("class_name", "pothole")

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2, cv2.LINE_AA)
        label = f"{cls_name} {conf:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1 - 5, lh + 5)
        rx2 = min(w - 1, x1 + lw + 4)
        cv2.rectangle(annotated, (x1, max(0, ty - lh - 4)), (rx2, min(h - 1, ty + 2)), (255, 200, 0), -1)
        cv2.putText(annotated, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return annotated


def detect_potholes(
    image_input: Union[str, np.ndarray, Image.Image],
    use_enhancement: bool = True,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    enable_shadow_filter: bool = True,
    edge_density_thresh: float = DEFAULT_EDGE_DENSITY_THRESHOLD,
    texture_var_thresh: float = DEFAULT_TEXTURE_VAR_THRESHOLD,
    sev_low_thresh: float = DEFAULT_SEVERITY_LOW_THRESH,
    sev_high_thresh: float = DEFAULT_SEVERITY_HIGH_THRESH,
    model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Complete end-to-end inference execution:
      1. Preprocessing (Resize 640x640)
      2. Optional Stage 2 CLAHE enhancement
      3. YOLOv8 detection
      4. Shadow detection & filtering
      5. Pothole severity classification
      6. Visual annotation generation
    """
    start_time = time.perf_counter()

    # Step 1: Preprocess to 640x640
    raw_bgr = load_image(image_input)
    resized_bgr, gray, blurred = stage1_preprocess(raw_bgr, target_size=(640, 640))

    # Step 2: Apply enhancement if requested
    if use_enhancement:
        enhanced_bgr, _, mean_bright, clip_used = stage2_enhance(resized_bgr, blurred)
        inference_img = enhanced_bgr
    else:
        enhanced_bgr = resized_bgr
        mean_bright = float(np.mean(gray))
        clip_used = 0.0

    # Step 3: Run YOLOv8 object detection
    model_entry = get_yolo_model(model_path)
    yolo_model = model_entry["model"]

    # Inference using RGB image
    inference_rgb = cv2.cvtColor(inference_img, cv2.COLOR_BGR2RGB)
    results = yolo_model.predict(
        source=inference_rgb,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=640,
        verbose=False,
    )

    raw_detections: List[Dict[str, Any]] = []
    if len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
            conf = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            cls_name = yolo_model.names.get(cls_id, "pothole")

            raw_detections.append({
                "bbox": xyxy,
                "confidence": round(conf, 3),
                "class_id": cls_id,
                "class_name": cls_name,
            })

    # Step 4: Shadow filtering
    if enable_shadow_filter and len(raw_detections) > 0:
        retained, rejected = filter_detections_by_shadow(
            image_bgr=resized_bgr,  # Always evaluate physical road texture on natural image
            detections=raw_detections,
            edge_density_thresh=edge_density_thresh,
            texture_var_thresh=texture_var_thresh,
        )
    else:
        retained = raw_detections.copy()
        rejected = []

    # Step 5: Severity classification
    retained_classified = classify_detections_severity(
        retained,
        image_shape=(640, 640),
        low_thresh=sev_low_thresh,
        high_thresh=sev_high_thresh,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    # Step 6: Render visual outputs
    annotated_raw_bgr = draw_raw_detections(resized_bgr, raw_detections)
    annotated_final_bgr = draw_detection_annotations(
        resized_bgr, retained_classified, rejected, show_rejected=enable_shadow_filter
    )

    # Convert to RGB for display in Gradio and PIL
    orig_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    annotated_raw_rgb = cv2.cvtColor(annotated_raw_bgr, cv2.COLOR_BGR2RGB)
    annotated_final_rgb = cv2.cvtColor(annotated_final_bgr, cv2.COLOR_BGR2RGB)

    sev_summary = summarize_severity_counts(retained_classified)

    return {
        "original_rgb": orig_rgb,
        "enhanced_rgb": enhanced_rgb,
        "annotated_raw_rgb": annotated_raw_rgb,
        "annotated_final_rgb": annotated_final_rgb,
        "pothole_count": len(retained_classified),
        "raw_detection_count": len(raw_detections),
        "shadows_filtered_count": len(rejected),
        "severity_summary": sev_summary,
        "retained_detections": retained_classified,
        "rejected_detections": rejected,
        "mean_brightness": round(mean_bright, 1),
        "adaptive_clip_limit": round(clip_used, 2),
        "processing_time_ms": round(elapsed_ms, 1),
        "model_path": model_entry["path"],
        "is_custom_trained": model_entry["is_custom"],
        "model_description": model_entry["description"],
    }

"""
SadakScan - Shadow Detection and Heuristic Filtering Module
===========================================================
Addresses one of the most critical failure modes in road defect vision:
Shadows cast by trees, overhead structures, vehicles, or buildings often produce
dark, low-reflectance road patches that visual models mistake for potholes.

Methodology:
  1. Edge Density Analysis:
     - Real potholes have jagged, fractured perimeter rims and internal asphalt fracture lines.
     - Shadows on asphalt produce very few internal high-frequency edges.
     - Edge Density = (Count of Canny edge pixels in ROI) / (Total pixels in ROI).

  2. Texture Variation Analysis:
     - Potholes exhibit high surface roughness, aggregate exposure, and irregular depths.
     - Shadows cast over road surfaces preserve the uniform, low-variance texture of the asphalt.
     - Texture Variation = Standard deviation of pixel intensities within the ROI.

Decision Heuristic:
  If (Edge Density < threshold_edge) AND (Texture Variation < threshold_texture):
      Flagged as POTENTIAL SHADOW FALSE POSITIVE (Rejected).
  Else:
      Retained as GENUINE POTHOLE.

NOTE: This is a domain-specific heuristic filter designed to assist YOLOv8,
and requires validation on diverse Indian road scenarios.
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Tuple


# Default thresholds based on benchmark research on Indian road surfaces
DEFAULT_EDGE_DENSITY_THRESHOLD = 0.04
DEFAULT_TEXTURE_VAR_THRESHOLD = 12.0


def compute_roi_edge_density(roi_gray: np.ndarray) -> float:
    """
    Calculates the proportion of edge pixels inside the region of interest.
    Edge Density = (Count of edge pixels) / (Total ROI pixels).
    """
    h, w = roi_gray.shape[:2]
    total_pixels = h * w
    if total_pixels == 0:
        return 0.0

    # Median-based automatic Canny edge detection
    median_val = np.median(roi_gray)
    lower = int(max(0, 0.66 * median_val))
    upper = int(min(255, 1.33 * median_val))
    if lower >= upper:
        lower, upper = 40, 120

    edges = cv2.Canny(roi_gray, lower, upper)
    edge_pixels = int(np.count_nonzero(edges))

    return float(edge_pixels / total_pixels)


def compute_roi_texture_variation(roi_gray: np.ndarray) -> float:
    """
    Measures the internal surface texture irregularity of the ROI
    using standard deviation of grayscale pixel intensities.
    Smooth shadow regions have low standard deviation (< 12.0),
    whereas broken potholes with debris/edges have higher standard deviation.
    """
    if roi_gray.size == 0:
        return 0.0
    return float(np.std(roi_gray))


def evaluate_detection_for_shadow(
    roi_bgr_or_gray: np.ndarray,
    bbox: List[int],
    edge_density_thresh: float = DEFAULT_EDGE_DENSITY_THRESHOLD,
    texture_var_thresh: float = DEFAULT_TEXTURE_VAR_THRESHOLD,
) -> Dict[str, Any]:
    """
    Evaluates a single detected bounding-box region to determine if it is
    likely a shadow artifact or a genuine road pothole.
    """
    # Guard against None, empty, or degenerate bounding boxes before OpenCV operations
    if roi_bgr_or_gray is None or roi_bgr_or_gray.size == 0 or roi_bgr_or_gray.shape[0] < 3 or roi_bgr_or_gray.shape[1] < 3:
        return {
            "bbox": bbox,
            "edge_density": 0.0,
            "texture_variation": 0.0,
            "is_shadow": False,
            "decision": "RETAINED (BBox too small to reliably test)",
            "reason": "Bounding box too small for statistical shadow texture test.",
        }

    if len(roi_bgr_or_gray.shape) == 3:
        roi_gray = cv2.cvtColor(roi_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        roi_gray = roi_bgr_or_gray

    h, w = roi_gray.shape[:2]

    edge_density = compute_roi_edge_density(roi_gray)
    texture_var = compute_roi_texture_variation(roi_gray)

    is_low_edge = edge_density < edge_density_thresh
    is_low_texture = texture_var < texture_var_thresh

    # A region is flagged as shadow only if BOTH edge density and texture variation are low
    is_shadow = is_low_edge and is_low_texture

    if is_shadow:
        decision = "FLAGGED AS SHADOW (False Positive Filtered)"
        reason = (
            f"Edge density ({edge_density:.4f} < {edge_density_thresh:.2f}) and "
            f"texture variance ({texture_var:.1f} < {texture_var_thresh:.1f}) indicate "
            f"a smooth, uniform shadow surface without structural fracture."
        )
    else:
        decision = "RETAINED AS POTHOLE"
        if not is_low_edge and not is_low_texture:
            reason = (
                f"High edge density ({edge_density:.4f} >= {edge_density_thresh:.2f}) and "
                f"high texture variance ({texture_var:.1f} >= {texture_var_thresh:.1f}) "
                f"confirm jagged pothole cavity features."
            )
        elif not is_low_edge:
            reason = (
                f"Edge density ({edge_density:.4f} >= {edge_density_thresh:.2f}) "
                f"exceeds shadow cutoff, revealing structural road fracture."
            )
        else:
            reason = (
                f"Texture variance ({texture_var:.1f} >= {texture_var_thresh:.1f}) "
                f"exceeds shadow cutoff, showing internal depth and aggregate variation."
            )

    return {
        "bbox": bbox,
        "edge_density": round(edge_density, 4),
        "texture_variation": round(texture_var, 2),
        "is_shadow": is_shadow,
        "decision": decision,
        "reason": reason,
    }


def filter_detections_by_shadow(
    image_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    edge_density_thresh: float = DEFAULT_EDGE_DENSITY_THRESHOLD,
    texture_var_thresh: float = DEFAULT_TEXTURE_VAR_THRESHOLD,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Applies the shadow filter across a batch of raw YOLO detections.
    Returns:
      - retained_detections: Genuine potholes
      - rejected_detections: Flagged shadow false positives
    """
    img_h, img_w = image_bgr.shape[:2]
    retained = []
    rejected = []

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        # Clamp coordinates to image boundaries
        x1 = max(0, min(int(round(x1)), img_w - 1))
        y1 = max(0, min(int(round(y1)), img_h - 1))
        x2 = max(0, min(int(round(x2)), img_w))
        y2 = max(0, min(int(round(y2)), img_h))

        roi = image_bgr[y1:y2, x1:x2]
        shadow_eval = evaluate_detection_for_shadow(
            roi,
            bbox=[x1, y1, x2, y2],
            edge_density_thresh=edge_density_thresh,
            texture_var_thresh=texture_var_thresh,
        )

        det_enriched = {**det, **shadow_eval}

        if shadow_eval["is_shadow"]:
            rejected.append(det_enriched)
        else:
            retained.append(det_enriched)

    return retained, rejected

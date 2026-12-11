"""
SadakScan - Pothole Severity Classification Module
==================================================
Classifies detected road potholes into three visual hazard categories:
  - LOW: Small surface blemishes or minor potholes (< low_threshold % of image area)
  - MEDIUM: Moderate road cavities occupying noticeable driving lane space
  - HIGH: Severe, expansive potholes posing critical risk to vehicular safety

Methodology:
  Uses the bounding-box surface area relative to total image area:
      Area % = (BBox Width * BBox Height) / (Image Width * Image Height) * 100%

DISCLAIMER:
  Bounding-box area provides an initial visual footprint estimate from a 2D camera
  perspective. It does NOT directly measure pothole depth, volumetric asphalt loss,
  or physical structural damage.
"""

from typing import Dict, Any, List, Tuple


DEFAULT_SEVERITY_LOW_THRESH = 1.2    # < 1.2% of image area is LOW
DEFAULT_SEVERITY_HIGH_THRESH = 3.8   # > 3.8% of image area is HIGH


# BGR Color coding for annotations
SEVERITY_COLORS = {
    "LOW": (40, 200, 40),       # Green
    "MEDIUM": (0, 165, 255),    # Orange
    "HIGH": (0, 0, 230),        # Red
    "SHADOW": (128, 128, 128),  # Gray (filtered)
}

# Hex colors for web UI badges
SEVERITY_HEX = {
    "LOW": "#10b981",
    "MEDIUM": "#f59e0b",
    "HIGH": "#ef4444",
    "SHADOW": "#6b7280",
}


def classify_pothole_severity(
    bbox: List[int],
    image_shape: Tuple[int, int],
    low_thresh: float = DEFAULT_SEVERITY_LOW_THRESH,
    high_thresh: float = DEFAULT_SEVERITY_HIGH_THRESH,
) -> Dict[str, Any]:
    """
    Computes visual severity for a single bounding box relative to the image size.
    """
    img_h, img_w = image_shape[:2]
    total_area = max(1, img_h * img_w)

    x1, y1, x2, y2 = bbox
    box_w = max(0, x2 - x1)
    box_h = max(0, y2 - y1)
    box_area = box_w * box_h

    area_percentage = (box_area / total_area) * 100.0

    if area_percentage < low_thresh:
        category = "LOW"
        description = "Minor surface disturbance or small early-stage pothole."
    elif area_percentage < high_thresh:
        category = "MEDIUM"
        description = "Moderate road hazard requiring vehicle maneuver or slowing."
    else:
        category = "HIGH"
        description = "Critical large cavity posing severe suspension and safety hazard."

    return {
        "severity": category,
        "area_pixels": int(box_area),
        "area_percentage": round(area_percentage, 2),
        "color_bgr": SEVERITY_COLORS[category],
        "color_hex": SEVERITY_HEX[category],
        "description": description,
    }


def classify_detections_severity(
    detections: List[Dict[str, Any]],
    image_shape: Tuple[int, int],
    low_thresh: float = DEFAULT_SEVERITY_LOW_THRESH,
    high_thresh: float = DEFAULT_SEVERITY_HIGH_THRESH,
) -> List[Dict[str, Any]]:
    """
    Enriches a list of detection dictionaries with severity classification.
    """
    enriched = []
    for det in detections:
        sev_info = classify_pothole_severity(
            det["bbox"],
            image_shape=image_shape,
            low_thresh=low_thresh,
            high_thresh=high_thresh,
        )
        enriched.append({**det, **sev_info})
    return enriched


def summarize_severity_counts(detections: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Aggregates the count of detections by severity level.
    """
    counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    for det in detections:
        sev = det.get("severity", "LOW")
        if sev in counts:
            counts[sev] += 1
        else:
            counts[sev] = 1
    return counts

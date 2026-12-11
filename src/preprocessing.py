"""
SadakScan - CVIP Preprocessing and Enhancement Pipeline
=======================================================
Implements the 5-stage Computer Vision and Image Processing (CVIP) pipeline
using OpenCV and NumPy:
  STAGE 1: Preprocessing (Resize 640x640, Grayscale, Gaussian Blur 5x5, Noise Reduction)
  STAGE 2: Adaptive Image Enhancement (Contrast Stretching, Brightness-Adaptive CLAHE)
  STAGE 3: Edge Detection (Adaptive Canny Edge Detection)
  STAGE 4: Thresholding & Morphology (Otsu Thresholding, Morphological Filtering)
  STAGE 5: Contour Detection & Candidate Filtering (Area-based Region Identification)

Author: SadakScan Team
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Tuple, List, Union


def load_image(image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
    """
    Safely loads and converts an image input (file path, PIL Image, or numpy array)
    into a standard BGR numpy array.
    """
    if image_input is None:
        raise ValueError("No image provided (image_input is None).")

    if isinstance(image_input, str):
        # Use PIL first to handle unicode / special character paths reliably on Windows
        try:
            with Image.open(image_input) as pil_img:
                rgb_arr = np.array(pil_img.convert("RGB"))
                return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        except Exception:
            img = cv2.imread(image_input)
            if img is None:
                raise FileNotFoundError(f"Could not read image from path: {image_input}")
            return img
    elif isinstance(image_input, Image.Image):
        # Convert PIL (RGB) to OpenCV (BGR)
        rgb_arr = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    elif isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise ValueError("Provided numpy image array is empty.")
        if len(image_input.shape) == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        elif len(image_input.shape) == 3 and image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2BGR)
        elif len(image_input.shape) == 3 and image_input.shape[2] == 3:
            # Gradio provides RGB arrays by default; convert RGB to BGR for OpenCV
            return cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
        return image_input.copy()
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")


def stage1_preprocess(
    img_bgr: np.ndarray, target_size: Tuple[int, int] = (640, 640)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    STAGE 1: Preprocessing
    - Resize image to target 640x640
    - Convert to Grayscale
    - Apply Gaussian Blur with 5x5 kernel for high-frequency noise suppression
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Invalid or empty image provided to stage1_preprocess.")
    # 1. Resize to 640x640
    resized_bgr = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_AREA)

    # 2. Convert to Grayscale
    gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)

    # 3. Apply Gaussian Blur (5x5 kernel, sigma=1.2) to suppress camera grain and texture noise
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.2, sigmaY=1.2)

    return resized_bgr, gray, blurred


def stage2_enhance(
    img_bgr: np.ndarray, gray: np.ndarray, base_clip_limit: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    STAGE 2: Image Enhancement
    - Computes global brightness (mean intensity).
    - Adaptively adjusts CLAHE clipLimit: darker road images receive stronger contrast boosting.
    - Applies Contrast Stretching (min-max normalization).
    - Applies CLAHE in LAB color space to preserve chromatic consistency.
    """
    # 1. Measure image brightness (0 to 255)
    mean_brightness = float(np.mean(gray))

    # 2. Adaptive CLAHE tuning:
    # Under low light or deep shadow (brightness < 80), increase clip limit up to 4.5
    # Under standard lighting, use base_clip_limit (default 2.0)
    if mean_brightness < 75.0:
        adaptive_clip = min(5.0, base_clip_limit + (75.0 - mean_brightness) / 18.0)
    elif mean_brightness < 120.0:
        adaptive_clip = min(3.5, base_clip_limit + (120.0 - mean_brightness) / 35.0)
    else:
        adaptive_clip = base_clip_limit

    # 3. Contrast Stretching on Grayscale: stretch [min, max] to [0, 255]
    p_min, p_max = np.percentile(gray, (2, 98))
    if p_max > p_min:
        stretched_gray = np.clip((gray - p_min) * (255.0 / (p_max - p_min)), 0, 255).astype(np.uint8)
    else:
        stretched_gray = gray.copy()

    # 4. Color-preserving CLAHE in LAB color space:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=adaptive_clip, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge([enhanced_l, a_channel, b_channel])
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    return enhanced_bgr, stretched_gray, mean_brightness, adaptive_clip


def stage3_edge_detection(
    gray_or_blurred: np.ndarray, sigma: float = 0.33
) -> np.ndarray:
    """
    STAGE 3: Edge Detection
    - Applies Canny edge detection with automatic, median-derived thresholds.
    - Detects prominent road boundaries, cracks, and pothole rim edges.
    """
    median_val = np.median(gray_or_blurred)
    lower_thresh = int(max(0, (1.0 - sigma) * median_val))
    upper_thresh = int(min(255, (1.0 + sigma) * median_val))

    # Ensure valid threshold spread
    if lower_thresh >= upper_thresh:
        lower_thresh = 50
        upper_thresh = 150

    canny_edges = cv2.Canny(gray_or_blurred, lower_thresh, upper_thresh)
    return canny_edges


def stage4_thresholding(
    gray_img: np.ndarray, kernel_size: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    STAGE 4: Thresholding & Morphological Operations
    - Computes Otsu's optimal automatic threshold on inverted grayscale
      (potholes typically appear darker than the surrounding road surface).
    - Applies morphological Opening (removes noise) and Closing (bridges holes).
    - Generates a binary mask of potential dark road regions.
    """
    # Invert grayscale so dark road regions become bright foreground
    inverted = cv2.bitwise_not(gray_img)

    # Otsu's thresholding
    _, otsu_thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological filtering: Close to fill small holes inside potholes, Open to remove speckles
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    morphed = cv2.morphologyEx(otsu_thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel, iterations=1)

    return otsu_thresh, morphed


def stage5_contour_detection(
    binary_mask: np.ndarray,
    canvas_bgr: np.ndarray,
    min_area: int = 250,
    max_area_ratio: float = 0.40,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    STAGE 5: Contour Detection & Candidate Filtering
    - Finds external contours in the binary mask.
    - Filters contours by minimum area (removes gravel/grain) and maximum area
      (removes large uniform road sections or sky).
    - Returns visualized canvas with candidate bounding boxes and list of candidates.
    """
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = binary_mask.shape[:2]
    total_area = h * w
    max_area = total_area * max_area_ratio

    candidates: List[Dict[str, Any]] = []
    vis_img = canvas_bgr.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            candidates.append({
                "bbox": [x, y, x + bw, y + bh],
                "area": float(area),
                "area_percent": (area / total_area) * 100.0,
            })
            # Draw candidate region in cyan with a thin border
            cv2.rectangle(vis_img, (x, y), (x + bw, y + bh), (255, 200, 0), 2)
            cv2.drawContours(vis_img, [cnt], -1, (0, 255, 255), 1)

    return vis_img, candidates


def run_full_cvip_pipeline(
    image_input: Union[str, np.ndarray, Image.Image],
    target_size: Tuple[int, int] = (640, 640),
) -> Dict[str, Any]:
    """
    Executes all 5 stages of the CVIP pipeline sequentially and returns all
    intermediate visualizations, metrics, and enhanced images.
    """
    # Load input
    raw_bgr = load_image(image_input)

    # Stage 1: Preprocessing
    resized_bgr, gray, blurred = stage1_preprocess(raw_bgr, target_size)

    # Stage 2: Adaptive Enhancement
    enhanced_bgr, stretched_gray, mean_brightness, adaptive_clip = stage2_enhance(resized_bgr, blurred)

    # Stage 3: Edge Detection
    canny_edges = stage3_edge_detection(blurred)

    # Stage 4: Thresholding & Morphology
    otsu_thresh, morphed_mask = stage4_thresholding(blurred)

    # Stage 5: Contour Detection & Candidate Proposal
    contour_vis, candidates = stage5_contour_detection(morphed_mask, resized_bgr)

    return {
        "original_resized_bgr": resized_bgr,
        "grayscale": gray,
        "gaussian_blur": blurred,
        "enhanced_bgr": enhanced_bgr,
        "contrast_stretched": stretched_gray,
        "mean_brightness": mean_brightness,
        "adaptive_clip_limit": adaptive_clip,
        "canny_edges": canny_edges,
        "otsu_threshold": otsu_thresh,
        "morphological_mask": morphed_mask,
        "contour_visualization_bgr": contour_vis,
        "candidates": candidates,
        "candidate_count": len(candidates),
    }

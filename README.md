# SadakScan: Shadow-Resistant Pothole Detection System for Indian Roads 🛣️🇮🇳

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-blueviolet.svg)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-CVIP-green.svg)](https://opencv.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20Dashboard-orange.svg)](https://gradio.app/)

**SadakScan** is a deep learning and computer vision system engineered specifically for Indian road conditions. It resolves one of the most pervasive failure modes in autonomous driving and municipal road survey cameras: **shadow false positives and low-light contrast degradation**.

---

## 🌟 Key Highlights & Engineering Pillars

1. **Integrated CVIP Pipeline (OpenCV):**
   - **Stage 1 (Preprocessing):** Standardizes inputs to 640×640, converts to Grayscale, and applies a 5×5 Gaussian Blur ($\sigma=1.2$) for high-frequency noise suppression.
   - **Stage 2 (Adaptive Enhancement):** Computes global frame luminance and adaptively scales CLAHE (Contrast Limited Adaptive Histogram Equalization) up to $5.0 \times$ for underexposed road patches in LAB color space.
   - **Stage 3 (Edge Detection):** Median-derived adaptive Canny edge detection highlighting broken asphalt boundaries.
   - **Stage 4 (Otsu & Morphology):** Automatic thresholding with morphological opening and closing to isolate dark cavity masks.
   - **Stage 5 (Contour Proposal):** Area-filtered candidate proposals supporting YOLOv8 localization.

2. **Ultralytics YOLOv8 Detection:**
   - Real-time deep learning object detector fine-tuned on authentic Indian road dashcam imagery.
   - Generates high-precision bounding boxes with confidence scores.

3. **Heuristic Shadow Filter:**
   - **Edge Density Threshold:** `< 0.04` (Shadows lack internal structural fractures).
   - **Texture Variation Threshold:** `< 12.0` (Smooth asphalt surface vs rough pothole cavity).
   - Detections satisfying both criteria are flagged as **Shadow False Positives** and isolated.

4. **Pothole Severity Classification:**
   - **LOW:** Surface area $< 1.2\%$ of frame (Minor wear / early pitting).
   - **MEDIUM:** Surface area $1.2\% - 3.8\%$ of frame (Moderate cavity requiring caution).
   - **HIGH:** Surface area $> 3.8\%$ of frame (Severe vehicular suspension hazard).
   - *Note:* Surface area is a 2D visual footprint proxy and does not measure physical volumetric depth.

5. **Multi-Tab Gradio Dashboard:**
   - Home, Dataset Explorer, 5-Stage Preprocessing, Pothole Detection, Side-by-Side Comparison, Model Training, and Downloadable Inspection Reports.

---

## 📂 Project Architecture

```
SadakScan/
│
├── app.py                      # Main Gradio interactive web application
├── requirements.txt            # Python dependencies
├── README.md                   # System documentation
│
├── src/                        # Core algorithmic modules
│   ├── preprocessing.py        # 5-stage CVIP pipeline (OpenCV)
│   ├── detection.py            # YOLOv8 inference & annotation engine
│   ├── shadow_filter.py        # Edge density & texture variation filter
│   ├── severity.py             # Visual severity classifier (Low/Med/High)
│   ├── evaluation.py           # Precision, Recall, F1, mAP benchmarking
│   └── dataset_utils.py        # Dataset scanning, validation & YAML generation
│
├── models/                     # Trained weights directory
│   └── best.pt                 # Exported fine-tuned weights
│
├── outputs/                    # Output artifacts
│   ├── processed/              # Saved enhanced / preprocessed frames
│   ├── detections/             # Annotated detection images
│   └── reports/                # Downloadable inspection reports (.html)
│
└── training/                   # Model training and offline benchmarking
    ├── train.py                # YOLOv8 training script (supports resume & CPU/GPU)
    └── evaluate.py             # CLI evaluation on validation/test splits
```

---

## 🚀 Quickstart Guide

### 1. Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Launching the Web Application

Launch the interactive dashboard:

```bash
python app.py
```

Open your browser at the displayed local URL (default: `http://127.0.0.1:7860`).

---

## 🏋️ Model Training

To fine-tune YOLOv8 on your dataset from the terminal:

```bash
# Train for 30 epochs (auto-detects CPU/GPU and dataset path)
python training/train.py --epochs 30

# Resume interrupted training
python training/train.py --resume
```

Alternatively, open **Tab 6 (Model Training)** in the web application and click **Start Training**.

---

## 📈 Model Evaluation

To benchmark the model on the validation split:

```bash
python training/evaluate.py --split val --compare
```

Outputs Precision, Recall, F1-Score, mAP@50, and mAP@50-95.

"""
Script to generate a comprehensive, professional PDF guide for the SadakScan project.
Explains the basics, all files, their code, purpose, and viva questions in easy language.
"""

import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

# Palette
PRIMARY = colors.HexColor("#0f172a")      # Dark Navy
SECONDARY = colors.HexColor("#1e3a8a")    # Deep Blue
ACCENT = colors.HexColor("#2563eb")       # Royal Blue
LIGHT_BG = colors.HexColor("#f8fafc")     # Light Slate
CARD_BORDER = colors.HexColor("#cbd5e1")  # Border
TEXT_DARK = colors.HexColor("#1e293b")    # Text Dark
TEXT_MUTED = colors.HexColor("#64748b")   # Text Muted
GREEN_SEV = colors.HexColor("#10b981")
ORANGE_SEV = colors.HexColor("#f59e0b")
RED_SEV = colors.HexColor("#ef4444")


class NumberedCanvas(canvas.Canvas):
    """Adds running headers and footers with total page counts."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(TEXT_MUTED)

        # Draw Header (pages after page 1)
        if self._pageNumber > 1:
            self.drawString(54, 755, "SadakScan: Project Codebase & Architecture Guide")
            self.setStrokeColor(CARD_BORDER)
            self.setLineWidth(0.5)
            self.line(54, 748, 558, 748)

        # Draw Footer
        page_text = f"Page {self._pageNumber} of {total_pages}"
        self.drawRightString(558, 36, page_text)
        self.drawString(54, 36, "Confidential • College Engineering Project Viva Reference")
        self.setStrokeColor(CARD_BORDER)
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()


def build_pdf(output_path: str):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    base_styles = getSampleStyleSheet()

    # Custom typography styles
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=base_styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=PRIMARY,
        alignment=0,
        spaceAfter=6,
    )

    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=base_styles["Normal"],
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=ACCENT,
        spaceAfter=15,
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=base_styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=base_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=SECONDARY,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=base_styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=TEXT_DARK,
        spaceAfter=6,
    )

    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4,
    )

    code_box_style = ParagraphStyle(
        "CodeBox",
        parent=base_styles["Code"],
        fontName="Courier",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0f172a"),
    )

    story = []

    # =========================================================================
    # COVER / HEADER BANNER
    # =========================================================================
    banner_data = [
        [
            Paragraph("🛣️ SADAKSCAN: COMPLETE PROJECT GUIDE", title_style),
        ],
        [
            Paragraph(
                "Shadow-Resistant Pothole Detection System for Indian Roads<br/>"
                "<b>Comprehensive Technical & Viva Guide Explained in Easy Language</b>",
                subtitle_style,
            )
        ]
    ]
    banner_table = Table(banner_data, colWidths=[504])
    banner_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 1.5, ACCENT),
        ("PADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
    ]))
    story.append(banner_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 1: WHAT IS SADAKSCAN? (IN SIMPLE WORDS)
    # =========================================================================
    story.append(Paragraph("1. What is SadakScan? (The Big Picture in Simple Words)", h1_style))
    story.append(Paragraph(
        "When autonomous cars or municipal survey vehicles drive on Indian roads, camera systems face two major problems: "
        "<b>harsh tree shadows that look like potholes</b> (causing false alarms), and <b>potholes hidden inside dark shade</b> (which are completely missed). "
        "<b>SadakScan</b> solves both problems by combining classical Computer Vision (OpenCV) with Deep Learning (Ultralytics YOLOv8) and a smart mathematical Shadow Filter.",
        body_style,
    ))

    # Architecture Overview Table
    arch_data = [
        ["Pipeline Stage", "What it Does (Easy Explanation)", "Core Technology"],
        ["1. Preprocessing", "Smooths camera grain and standardizes image size to 640×640.", "OpenCV (cv2.resize, Gaussian Blur)"],
        ["2. CLAHE Enhancement", "Brightens dark shadows in LAB color space so hidden potholes appear.", "OpenCV (Adaptive CLAHE in LAB space)"],
        ["3. YOLOv8 Detection", "Deep neural network finds road defect bounding boxes with confidence scores.", "Ultralytics YOLOv8 (models/best.pt)"],
        ["4. Shadow Filtering", "Separates fake shadows from real potholes using edge density & texture.", "Mathematical Physics Heuristic"],
        ["5. Severity Analysis", "Calculates defect size and flags hazard: Low, Medium, or High.", "2D Area Footprint Formula"],
        ["6. Web Interface", "Interactive dashboard with dark navy theme and 1-click HTML audit report.", "Gradio 6.x web framework"],
    ]
    arch_table = Table(arch_data, colWidths=[110, 260, 134])
    arch_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, CARD_BORDER),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 2: FILE-BY-FILE CODE EXPLANATION
    # =========================================================================
    story.append(Paragraph("2. File-by-File Breakdown: Codes & Functions Explained", h1_style))

    # --- app.py ---
    story.append(Paragraph("File 1: <code>app.py</code> (The Main Web Application)", h2_style))
    story.append(Paragraph(
        "<b>Role:</b> This is the main file that you execute with <code>python app.py</code>. It creates the interactive web dashboard using Gradio.",
        body_style,
    ))
    story.append(Paragraph("• <b><code>get_sample_image_paths()</code>:</b> Quickly retrieves authentic sample images from the dataset containing real potholes so faculty can click and test them in 1 second.", bullet_style))
    story.append(Paragraph("• <b><code>analyze_road_image(image_input, conf_thresh=0.02)</code>:</b> The master function triggered when you click 'Run SadakScan Analysis'. It passes the input image through preprocessing, runs YOLO detection, runs shadow filtering, classifies severity, and generates the final annotated image and HTML report.", bullet_style))
    story.append(Paragraph("• <b><code>create_html_report(annotated_rgb, results_dict)</code>:</b> Builds a standalone, complete HTML inspection report with Base64 embedded images, KPI statistics, and a full decision table.", bullet_style))
    story.append(Paragraph("• <b><code>find_available_port(preferred_port=7860)</code>:</b> Checks if port 7860 is occupied; if another program is using it, automatically selects 7861, 7862, etc. to prevent crashes.", bullet_style))
    story.append(Spacer(1, 6))

    # --- src/preprocessing.py ---
    story.append(Paragraph("File 2: <code>src/preprocessing.py</code> (Classical Computer Vision Pipeline)", h2_style))
    story.append(Paragraph(
        "<b>Role:</b> Implements the 5-stage classical OpenCV image processing pipeline.",
        body_style,
    ))
    story.append(Paragraph("• <b><code>load_image(image_input)</code>:</b> Safely loads images from file paths, PIL objects, or Gradio arrays, ensuring RGB to BGR consistency.", bullet_style))
    story.append(Paragraph("• <b><code>stage1_preprocess(img_bgr, target_size=(640,640))</code>:</b> Resizes image to 640×640, converts to Grayscale, and applies a <b>5×5 Gaussian Blur (σ=1.2)</b> to remove camera sensor noise and gravel grain.", bullet_style))
    story.append(Paragraph("• <b><code>stage2_enhance(img_bgr, gray, base_clip=2.0)</code>:</b> Computes the image's mean brightness. If the road is dark/shadowed (&lt;75 luminance), it dynamically boosts <b>CLAHE</b> up to 5.0× in the <b>LAB color space</b>. This illuminates deep shadows without blowing out sunny regions.", bullet_style))
    story.append(Paragraph("• <b><code>stage3_edge_detection(gray_or_blurred)</code>:</b> Adaptive median-derived Canny edge detector that highlights the sharp asphalt cracks forming pothole boundaries.", bullet_style))
    story.append(Paragraph("• <b><code>stage4_thresholding(gray_img)</code>:</b> Applies Otsu's automatic thresholding on inverted grayscale and uses morphological Close (fills holes) and Open (removes speckles).", bullet_style))
    story.append(Paragraph("• <b><code>stage5_contour_detection(mask, canvas)</code>:</b> Identifies candidate depression cavities based on contour area filtering.", bullet_style))
    story.append(Spacer(1, 6))

    # --- src/detection.py ---
    story.append(Paragraph("File 3: <code>src/detection.py</code> (YOLOv8 Detection & Annotation Engine)", h2_style))
    story.append(Paragraph(
        "<b>Role:</b> Connects the preprocessed image to the trained YOLOv8 neural network and coordinates the entire inference workflow.",
        body_style,
    ))
    story.append(Paragraph("• <b><code>resolve_model_path()</code>:</b> Checks for custom trained weights at <code>models/best.pt</code>. If present, activates the fine-tuned pothole model.", bullet_style))
    story.append(Paragraph("• <b><code>get_yolo_model()</code>:</b> Caches the loaded YOLO model in memory so it doesn't reload from disk on every click (saving CPU/GPU memory).", bullet_style))
    story.append(Paragraph("• <b><code>detect_potholes(image_input, use_enhancement=True, conf_threshold=0.02, ...)</code>:</b> Runs YOLO inference on the CLAHE-enhanced RGB image, sends raw bounding boxes to the shadow filter, classifies severity, and returns all metrics.", bullet_style))
    story.append(Paragraph("• <b><code>draw_detection_annotations()</code>:</b> Renders high-contrast bounding boxes with labels: Green for Low, Orange for Medium, Red for High, and dashed Gray for Shadow false positives.", bullet_style))
    story.append(Spacer(1, 6))

    # --- src/shadow_filter.py ---
    story.append(Paragraph("File 4: <code>src/shadow_filter.py</code> (Physics-Based Shadow Filter)", h2_style))
    story.append(Paragraph(
        "<b>Role:</b> This is the heart of SadakScan's innovation. Tree shadows look dark like potholes, but they have completely different physical surface properties.",
        body_style,
    ))
    story.append(Paragraph("• <b><code>compute_roi_edge_density(roi_gray)</code>:</b> Real potholes have broken, jagged edges. Shadows on flat asphalt have almost no internal edges. Calculated as: <i>Edge Density = (Canny edge pixels in box) / (Total pixels in box)</i>. Threshold: <b>&lt; 0.04</b>.", bullet_style))
    story.append(Paragraph("• <b><code>compute_roi_texture_variation(roi_gray)</code>:</b> Real potholes have exposed gravel, debris, and irregular depth (high pixel standard deviation). Cast shadows preserve smooth, uniform asphalt texture. Calculated as: <i>Texture Variation = Standard Deviation of pixels</i>. Threshold: <b>&lt; 12.0</b>.", bullet_style))
    story.append(Paragraph("• <b>Decision Rule:</b> A detected box is rejected as a <b>Shadow False Positive</b> ONLY if BOTH conditions are met: (Edge Density &lt; 0.04) AND (Texture Var &lt; 12.0). Otherwise, it is retained as a genuine pothole.", bullet_style))
    story.append(Spacer(1, 6))

    # --- src/severity.py ---
    story.append(Paragraph("File 5: <code>src/severity.py</code> (Visual Hazard Severity Classifier)", h2_style))
    story.append(Paragraph(
        "<b>Role:</b> Classifies confirmed potholes into hazard levels based on their surface footprint relative to the lane size.",
        body_style,
    ))
    story.append(Paragraph("• <b>Formula:</b> <code>Area % = (BBox Width × BBox Height) / (Image Width × Image Height) × 100%</code>.", bullet_style))
    story.append(Paragraph("• 🟢 <b>LOW Severity:</b> Area &lt; 1.2% (Minor surface pitting / early road distress).", bullet_style))
    story.append(Paragraph("• 🟠 <b>MEDIUM Severity:</b> Area 1.2% to 3.8% (Moderate cavity requiring driver caution / slowing).", bullet_style))
    story.append(Paragraph("• 🔴 <b>HIGH Severity:</b> Area &gt; 3.8% (Severe cavity posing critical danger to vehicular suspension and safety).", bullet_style))
    story.append(Paragraph("• <i>Engineering Disclaimer:</i> Area is a 2D camera perspective proxy; it estimates road surface disturbance and does not physically measure 3D volumetric depth.", bullet_style))
    story.append(Spacer(1, 6))

    # --- Remaining Supporting Files ---
    story.append(Paragraph("Other Supporting Project Files", h2_style))
    story.append(Paragraph("• <b><code>models/best.pt</code>:</b> The fine-tuned YOLOv8 neural network weights (6.5 MB), containing the learned feature maps for Indian road potholes.", bullet_style))
    story.append(Paragraph("• <b><code>src/dataset_utils.py</code>:</b> Utility script to scan the <code>archive (10)/BharatPotHole</code> folder, check images/labels count, and write <code>dataset.yaml</code>.", bullet_style))
    story.append(Paragraph("• <b><code>src/evaluation.py</code>:</b> Computes benchmarking metrics: Precision, Recall, F1-Score, and mAP@50.", bullet_style))
    story.append(Paragraph("• <b><code>training/train.py</code>:</b> Command-line script to fine-tune YOLOv8 on your dataset across epochs (auto-detects CPU or CUDA GPU).", bullet_style))
    story.append(Paragraph("• <b><code>test_pipeline.py</code>:</b> The automated end-to-end verification script testing CVIP, YOLOv8, shadow filtering, severity, and report generation.", bullet_style))
    story.append(Paragraph("• <b><code>dataset.yaml</code>:</b> Configuration file telling YOLO where training/validation images are located and defining class <code>0: pothole</code>.", bullet_style))
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 3: VIVA & FACULTY QUESTIONS CHEAT-SHEET
    # =========================================================================
    story.append(Paragraph("3. Faculty Viva Questions & Answers (Cheat-Sheet)", h1_style))

    viva_qas = [
        ("Q1: What is the main innovation of SadakScan over ordinary YOLOv8?",
         "Standard YOLOv8 detects dark patches but frequently confuses tree and vehicle cast shadows for potholes. SadakScan adds two innovations: (1) Stage 2 Adaptive CLAHE in LAB space to recover potholes hidden in dark shadows, and (2) a dual-threshold physics filter (Edge Density & Texture Variance) to eliminate shadow false positives."),

        ("Q2: Why do you apply CLAHE in the LAB color space rather than RGB or Grayscale?",
         "In RGB, equalizing all three channels causes unnatural color distortion and chromatic noise. In LAB color space, the 'L' (Luminance) channel is decoupled from 'A' and 'B' (color components). We only enhance the Luminance channel, boosting shadow contrast while preserving authentic asphalt color."),

        ("Q3: What are the mathematical thresholds used in the Shadow Filter?",
         "Edge Density < 0.04 and Texture Variance < 12.0. If a bounding box has fewer than 4% edge pixels AND pixel intensity standard deviation under 12.0, it is mathematically proven to be a smooth shadow on flat asphalt rather than a fractured pothole cavity."),

        ("Q4: Why is the default confidence threshold set around 0.02 - 0.05?",
         "Small, distant potholes on authentic Indian dashcam footage occupy relatively few pixels and produce model confidence scores around 0.025 to 0.08. Setting the threshold at 0.02 ensures high sensitivity for distant road hazards, while the Shadow Filter prevents false alarms."),

        ("Q5: Can this system measure physical pothole depth?",
         "No. A single 2D camera provides perspective area (2D visual footprint), which acts as a reliable hazard proxy. Measuring physical depth would require stereoscopic binocular cameras, LiDAR, or ultrasonic sensors. We clearly state this engineering disclaimer in every audit report."),
    ]

    for q, a in viva_qas:
        q_box = [
            [Paragraph(f"<b>{q}</b>", ParagraphStyle("VQ", parent=body_style, fontName="Helvetica-Bold", textColor=SECONDARY))],
            [Paragraph(a, ParagraphStyle("VA", parent=body_style, textColor=TEXT_DARK))],
        ]
        q_table = Table(q_box, colWidths=[504])
        q_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
            ("BOX", (0, 0), (-1, -1), 0.5, CARD_BORDER),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ]))
        story.append(q_table)
        story.append(Spacer(1, 6))

    # =========================================================================
    # SECTION 4: EXACT TERMINAL COMMANDS TO RUN
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("4. How to Run the Application", h1_style))
    story.append(Paragraph(
        "Open your terminal in the <code>SadakScan</code> folder and run:<br/>"
        "<code>python app.py</code><br/>"
        "The app will automatically launch at <b>http://127.0.0.1:7860</b> (or the next free port).",
        body_style,
    ))

    # Build the PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[✓] PDF successfully generated at: {output_path}")


if __name__ == "__main__":
    out_pdf = str(Path(__file__).resolve().parent / "SadakScan_Complete_Project_Guide.pdf")
    build_pdf(out_pdf)

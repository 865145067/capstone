from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image


ROOT = Path(r"D:\capstone\capstone\paper\poster")
ASSETS = ROOT / "oldstyle_assets_v5"
GENERATED = ROOT / "oldstyle_assets_v10_clean"
OUT = ROOT / "Capstone_Poster_OldStyle_v10.pptx"


def build_clean_assets():
    GENERATED.mkdir(exist_ok=True)

    # Clean logo crop from the original research poster without spilling title text.
    src = Image.open(ROOT / "research_base_preview.png")
    src.crop((0, 0, 290, 240)).save(GENERATED / "logo_clean.png")
    src.crop((1960, 0, 2244, 250)).save(GENERATED / "csmt_badge.png")

    # Recreate the blue gradient title strips so no old words remain underneath.
    w, h = 900, 80
    img = Image.new("RGB", (w, h), "white")
    left = (108, 154, 227)
    white = (255, 255, 255)
    for x in range(w):
        t = x / (w - 1)
        if t < 0.20:
            c = left
        else:
            tt = min(1.0, (t - 0.20) / 0.80)
            c = tuple(int(left[i] * (1 - tt) + white[i] * tt) for i in range(3))
        for y in range(h):
            img.putpixel((x, y), c)
    img.save(GENERATED / "bar.png")


def add_textbox(slide, x, y, w, h, text, size=16, bold=False, name="Arial",
                color=RGBColor(0, 0, 0), align=PP_ALIGN.LEFT,
                margins=(0.02, 0.02, 0.02, 0.02), line_spacing=1.12):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(margins[0])
    tf.margin_right = Inches(margins[1])
    tf.margin_top = Inches(margins[2])
    tf.margin_bottom = Inches(margins[3])

    paragraphs = text.split("\n")
    first = True
    for block in paragraphs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = block
        p.alignment = align
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        p.line_spacing = line_spacing
        for run in p.runs:
            run.font.name = name
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
    return shape


def add_caption(slide, x, y, w, text):
    return add_textbox(
        slide, x, y, w, 0.38, text,
        size=14, bold=True, align=PP_ALIGN.CENTER,
        line_spacing=1.0
    )


def add_picture(slide, path, x, y, w=None, h=None):
    kwargs = {}
    if w is not None:
        kwargs["width"] = Inches(w)
    if h is not None:
        kwargs["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


def add_bar(slide, img_path, x, y, w, h, title):
    add_picture(slide, img_path, x, y, w=w, h=h)
    add_textbox(
        slide, x + 0.12, y + 0.04, w - 0.24, h - 0.08, title,
        size=25, bold=True, align=PP_ALIGN.LEFT, line_spacing=1.0
    )


def add_panel(slide, x, y, w, h, text, size=12.5, bold=False):
    panel = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    panel.fill.solid()
    panel.fill.fore_color.rgb = RGBColor(247, 249, 252)
    panel.line.color.rgb = RGBColor(195, 206, 225)
    panel.line.width = Pt(1.0)
    tf = panel.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.04)
    first = True
    for block in text.split("\n"):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = block
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        p.line_spacing = 1.02
        for run in p.runs:
            run.font.name = "Arial"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = RGBColor(35, 35, 35)
    return panel


def add_vertical_line(slide, x, y1, y2, color=RGBColor(210, 210, 210)):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y1), Inches(x), Inches(y2)
    )
    line.line.color.rgb = color
    line.line.width = Pt(1)


def main():
    build_clean_assets()
    prs = Presentation()
    prs.slide_width = 21374100
    prs.slide_height = 15113000
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # background
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(255, 255, 255)

    # subtle title separators like the original poster
    add_vertical_line(slide, 2.73, 0.0, 2.42)
    add_vertical_line(slide, 19.76, 0.0, 2.42)

    # header logos and title
    add_picture(slide, GENERATED / "logo_clean.png", 0.05, 0.0, w=2.82, h=2.38)
    add_picture(slide, GENERATED / "csmt_badge.png", 20.80, 0.08, w=1.82, h=1.82)

    add_textbox(
        slide, 3.18, 0.18, 16.30, 1.10,
        "A Multimodal Speech-Gesture Communication System\nwith Landmark-Based Gesture Understanding",
        size=28, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.05
    )
    add_textbox(
        slide, 5.10, 1.46, 6.30, 0.60,
        "Zhuoqing Zhong | Department of Computer Science and Technology",
        size=15, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.0
    )
    add_textbox(
        slide, 12.25, 1.46, 6.10, 0.60,
        "Faculty Advisor: Dr. Nasser Mustafa",
        size=15, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.0
    )
    add_textbox(
        slide, 4.65, 2.00, 14.05, 0.36,
        "Deployed prototype pathways: gesture-to-text, speech-to-text, text-to-speech, and text-to-gesture retrieval.",
        size=13.0, bold=False, align=PP_ALIGN.CENTER, line_spacing=1.0
    )

    # section bars
    add_bar(slide, str(GENERATED / "bar.png"), 0.00, 2.58, 5.30, 0.56, "Introduction")
    add_bar(slide, str(GENERATED / "bar.png"), 0.00, 10.75, 6.05, 0.56, "Methods and Materials")
    add_bar(slide, str(GENERATED / "bar.png"), 13.05, 5.05, 4.55, 0.56, "Results")
    add_bar(slide, str(GENERATED / "bar.png"), 18.38, 9.55, 4.95, 0.56, "Conclusions")
    add_bar(slide, str(GENERATED / "bar.png"), 18.38, 13.78, 4.95, 0.56, "References")

    # introduction
    intro_text = (
        "Daily communication often shifts between gesture, speech, and text rather than staying in one modality. "
        "This project develops a multimodal prototype that integrates gesture-to-text, speech-to-text, text-to-speech, "
        "and text-to-gesture within one interface.\n\n"
        "The operational objective is practical rather than purely offline: users can upload gesture videos, speak into "
        "the system, request synthesized audio, or retrieve gesture videos from text. One interface therefore supports "
        "several communication routes without forcing the user to remain in a single mode.\n\n"
        "The main trained contribution is the gesture-understanding branch. After local corpus verification, a curated "
        "WLASL30 benchmark was used to compare RGB baselines, deep-feature baselines, holistic landmarks, "
        "HolisticFocus, HolisticFocusV2, and a conservative rerank policy.\n\n"
        "The experimental narrative keeps the full sequence of ablations instead of only reporting one final checkpoint. "
        "This makes it easier to show which design choices improved performance and which branches remained useful only as comparisons."
    )
    add_textbox(slide, 0.20, 3.35, 5.12, 6.10, intro_text, size=13.8, line_spacing=1.07)

    # methods
    methods_text = (
        "The benchmark uses a verified WLASL30 subset with 301 training clips, 73 validation clips, and 51 test clips after local corpus checking. "
        "The deployed branch predicts 30 word-level ASL gloss labels, and gesture clips are sampled uniformly so that short-range motion can be compared across different durations.\n\n"
        "HolisticFocusV2 emphasizes hand shape, body-relative position, two-hand interaction, and short-range motion. "
        "The final training pipeline combines uniform frame sampling, HolisticFocusV2 extraction, class-balanced Random Forest classification, and confidence-aware reranking. "
        "RGB, deep-feature, holistic, HolisticFocus, HolisticFocusV2, and temporal landmark branches are all retained for controlled comparison, and the selected backend is connected to FastAPI services, Gradio upload and webcam entry points, TTS output, and retrieval-based rendering."
    )
    add_textbox(slide, 0.18, 11.38, 5.30, 5.05, methods_text, size=12.8, line_spacing=1.07)

    # analysis narrative
    analysis_text = (
        "The main benchmark keeps 301 training clips, 73 validation clips, and 51 test clips after corpus verification. "
        "HolisticFocusV2 replaces generic RGB cues with a more sign-aware landmark representation, while the final deployed branch combines class-balanced Random Forest learning with conservative reranking.\n\n"
        "An OpenHands-inspired temporal GRU model was trained on precomputed landmark sequences as a comparison branch. "
        "Across the full progression, the strongest gain appears when the representation shifts from generic visual cues to more sign-aware landmark structure, and only branches that remained stable under held-out evaluation were promoted into the final system."
    )
    add_textbox(slide, 5.60, 2.56, 6.10, 2.05, analysis_text, size=12.3, line_spacing=1.08)

    # center figures
    add_picture(slide, ASSETS / "progression.png", 6.00, 4.45, w=5.05, h=2.25)
    add_caption(slide, 5.92, 6.72, 5.32, "Figure 1. WLASL30 Progression")
    center_note = (
        "The progression confirms that landmark-aware representation produces the largest gain over RGB and deep baselines. "
        "HolisticFocusV2 remains the strongest single-model result before post-processing, and conservative reranking raises the deployed branch from 66.67% to 70.59%."
    )
    add_textbox(slide, 5.88, 7.10, 5.32, 1.05, center_note, size=11.5, line_spacing=1.01)

    add_picture(slide, ASSETS / "distrecall.png", 6.00, 9.92, w=5.20, h=2.58)
    add_caption(slide, 5.92, 12.53, 5.45, "Figure 2. WLASL30 Distribution and Recall")
    branch_text = (
        "The comparison set covers the deep baseline, the pose and fusion baseline, the holistic and tuned holistic branches, "
        "HolisticFocus, HolisticFocusV2, the final HolisticFocusV2 plus rerank backend, and the OpenHands-inspired temporal GRU branch."
    )
    add_textbox(slide, 5.62, 12.90, 5.72, 0.86, branch_text, size=11.8, line_spacing=1.02)
    add_picture(slide, ASSETS / "pipeline.png", 6.08, 13.66, w=4.78, h=1.28)
    add_caption(slide, 5.96, 14.98, 5.12, "Figure 3. Gesture-Understanding Pipeline")

    # third-column system description and right-column figures
    system_text = (
        "The prototype links four practical pathways: gesture-to-text, speech-to-text, "
        "text-to-speech, and text-to-gesture. FastAPI coordinates the gesture branch, "
        "Whisper ASR, TTS, retrieval backends, and the Gradio demonstration interface.\n\n"
        "The same backend is exposed through both API calls and the web interface, so local demonstration scenes and held-out evaluation rely on the same deployed logic."
    )
    add_textbox(slide, 12.08, 2.68, 5.18, 1.98, system_text, size=12.3, line_spacing=1.03)

    stage_compare = (
        "Test accuracy rises from 23.53% for the deep baseline to 33.33% for the pose and fusion branch, then to 54.90% for "
        "the holistic branch and 66.67% for HolisticFocusV2. The final reranked backend reaches 70.59%, while the temporal "
        "GRU comparison branch reaches 51.02%."
    )
    add_textbox(slide, 12.10, 5.76, 5.02, 1.06, stage_compare, size=11.2, line_spacing=1.0)

    add_picture(slide, ASSETS / "system.png", 18.86, 3.22, w=3.16, h=1.38)
    add_caption(slide, 18.32, 4.66, 4.26, "Figure 4. System Overview")

    qual_text = (
        "Representative deployed outputs provide qualitative evidence beyond the benchmark. "
        "These cases show stable predictions, candidate ranking, and integrated multimodal responses.\n\n"
        "They also confirm that the trained backend remains useful when accessed through the actual front-end workflow."
    )
    add_textbox(slide, 18.48, 4.76, 4.50, 1.38, qual_text, size=11.4, line_spacing=1.02)
    add_picture(slide, ASSETS / "qual.png", 18.84, 6.36, w=3.18, h=1.02)
    add_caption(slide, 18.18, 7.44, 4.84, "Figure 5. Representative Deployed Outputs")

    # results block
    add_picture(slide, ASSETS / "confusion.png", 12.98, 6.95, w=4.15, h=2.42)
    conf_note = (
        "The confusion matrix shows that the remaining errors cluster in a limited set of visually similar classes "
        "rather than being spread uniformly across the full vocabulary."
    )
    add_textbox(slide, 12.55, 9.45, 5.18, 0.82, conf_note, size=12.8, line_spacing=1.03)

    add_picture(slide, ASSETS / "prcurve.png", 12.98, 10.38, w=4.18, h=1.38)
    pr_note = (
        "The final rerank policy improves the held-out WLASL30 result from 34/51 to 36/51 "
        "and yields 70.59% test top-1."
    )
    add_textbox(slide, 12.50, 11.82, 5.20, 0.68, pr_note, size=12.8, line_spacing=1.02)

    # conclusions and references
    concl_text = (
        "This project delivers a multimodal communication prototype rather than an isolated offline recognizer. "
        "The strongest deployed branch combines HolisticFocusV2 landmarks, a class-balanced Random Forest classifier, "
        "and a conservative rerank policy. The OpenHands-inspired temporal GRU branch remained a useful comparison model, "
        "but it did not surpass the final deployed backend.\n\n"
        "The comparison history also shows that representational design mattered more than simply increasing model complexity. "
        "Performance improved most when the feature pipeline became more sign-aware and when conservative deployment-oriented calibration was added.\n\n"
        "Future work may explore stronger temporal modeling, larger vocabularies, and richer text-to-gesture generation."
    )
    add_textbox(slide, 18.52, 10.30, 4.58, 3.62, concl_text, size=12.0, line_spacing=1.05)

    refs_text = (
        "Representative references include Li et al. on word-level deep sign language recognition, Lugaresi et al. on MediaPipe, "
        "Breiman on Random Forests, Cho et al. on the RNN encoder-decoder, and Vaswani et al. on attention-based sequence modeling."
    )
    add_textbox(slide, 18.54, 14.42, 4.50, 1.50, refs_text, size=11.7, line_spacing=1.04)

    prs.save(str(OUT))
    print(OUT)


if __name__ == "__main__":
    main()

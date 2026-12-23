"""Generate a narrated Full HD (1280x720) walkthrough demo video explaining the entire project.

Uses:
  - Genuine high-res plots extracted from Akriti_Complete_Demonstration.ipynb
  - Architecture / FSM / Fusion diagrams from report/figures/
  - Real live annotated CCTV clips (abnormal, normal, movement-only toggle) from outputs/
  - Natural neural Indian English voiceover via edge-tts (en-IN-NeerjaNeural)
  - ffmpeg H.264 (yuv420p) + AAC (128 kbps) encoding compatible with all players
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import edge_tts
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs" / "_video_assets"
SLIDES_DIR = WORK / "slides"
AUDIO_DIR = WORK / "audio"
SEGS_DIR = WORK / "segments"
NB_PLOTS = WORK / "nb_plots"
FIGS = ROOT / "report" / "figures"
LOGO = Path("/home/shiva/Desktop/projects/report-kit/assets/logo.png")
OUT_MP4 = ROOT / "outputs" / "Akriti_Complete_Demo_Video.mp4"

W, H = 1280, 720
VOICE = "en-IN-NeerjaNeural"
RATE = "+2%"
FPS = 24
FFMPEG = str(Path.home() / ".local" / "bin" / "ffmpeg")

# Colors (clean academic dark-navy frame with bright white plot area for max readability)
BG_DARK = (15, 23, 42)        # #0f172a
HEADER_BG = (17, 24, 39)      # #111827
ACCENT = (56, 189, 248)       # #38bdf8
ACCENT_WARM = (245, 158, 11)  # #f59e0b
CARD_BG = (255, 255, 255)
TEXT_LIGHT = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
TEXT_DARK = (15, 23, 42)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


F_TITLE = load_font(36, bold=True)
F_SUB = load_font(20, bold=False)
F_HDR = load_font(22, bold=True)
F_BADGE = load_font(13, bold=True)
F_CAP = load_font(15, bold=False)
F_BODY = load_font(19, bold=False)
F_BODY_B = load_font(19, bold=True)
F_SMALL = load_font(14, bold=False)
F_KPI = load_font(30, bold=True)
F_KPI_LBL = load_font(14, bold=False)


def draw_progress_bar(draw: ImageDraw.ImageDraw, idx: int, total: int) -> None:
    frac = (idx + 1) / max(1, total)
    draw.rectangle([0, 0, W, 5], fill=(30, 41, 59))
    draw.rectangle([0, 0, int(W * frac), 5], fill=ACCENT)


def draw_header_footer(draw: ImageDraw.ImageDraw, section: str, title: str, caption: str, idx: int, total: int) -> None:
    draw_progress_bar(draw, idx, total)
    # Header bar
    draw.rectangle([0, 5, W, 62], fill=HEADER_BG)
    # Section badge
    bw = max(120, int(draw.textlength(section, font=F_BADGE)) + 24)
    draw.rounded_rectangle([24, 18, 24 + bw, 46], radius=6, fill=(14, 116, 144))
    draw.text((36, 24), section, font=F_BADGE, fill=(255, 255, 255))
    draw.text((40 + bw, 20), title, font=F_HDR, fill=TEXT_LIGHT)
    # Step indicator top-right
    step_txt = f"{idx + 1} / {total}"
    sw = draw.textlength(step_txt, font=F_SMALL)
    draw.text((W - 26 - sw, 25), step_txt, font=F_SMALL, fill=TEXT_MUTED)

    # Bottom caption/narration bar
    draw.rectangle([0, H - 78, W, H], fill=HEADER_BG)
    draw.line([(0, H - 78), (W, H - 78)], fill=(51, 65, 85), width=1)
    wrapped = textwrap.wrap(caption, width=116)[:2]
    y = H - 64 if len(wrapped) == 2 else H - 49
    for ln in wrapped:
        lw = draw.textlength(ln, font=F_CAP)
        draw.text(((W - lw) / 2, y), ln, font=F_CAP, fill=TEXT_LIGHT)
        y += 24


def paste_fit(canvas: Image.Image, img_path: Path, box: tuple[int, int, int, int], pad: int = 12, bg: tuple[int, int, int] = CARD_BG) -> None:
    x1, y1, x2, y2 = box
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x1, y1, x2, y2], radius=10, fill=bg)
    if not img_path.exists():
        draw.text((x1 + 24, y1 + 24), f"Missing: {img_path.name}", font=F_SUB, fill=(180, 30, 30))
        return
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        mw = (x2 - x1) - 2 * pad
        mh = (y2 - y1) - 2 * pad
        scale = min(mw / im.width, mh / im.height)
        nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = x1 + pad + (mw - nw) // 2
        oy = y1 + pad + (mh - nh) // 2
        canvas.paste(resized, (ox, oy))


def make_title_slide(out_png: Path, idx: int, total: int, caption: str) -> None:
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw_progress_bar(draw, idx, total)
    # Subtle accent bar
    draw.rectangle([80, 120, 165, 127], fill=ACCENT)
    draw.text((80, 145), "COMPLETE END-TO-END PROJECT DEMONSTRATION", font=F_BADGE, fill=ACCENT)
    lines = textwrap.wrap("An Intelligent Threat Detection Framework for Smart Surveillance", width=36)
    y = 185
    for ln in lines:
        draw.text((80, y), ln, font=F_TITLE, fill=TEXT_LIGHT)
        y += 48
    draw.text((80, y + 12), "Indian-Context Weapons  \u2022  HSEmotion + EMOTIC", font=F_SUB, fill=(186, 230, 253))
    draw.text((80, y + 38), "MCOV-F2 & Stalking  \u2022  BoT-SORT Re-ID  \u2022  Threat Fusion", font=F_SUB, fill=(186, 230, 253))
    draw.line([(80, y + 74), (820, y + 74)], fill=(51, 65, 85), width=2)
    draw.text((80, y + 92), "Akriti Jaiswal  |  Roll No. 205225004", font=F_BODY_B, fill=TEXT_LIGHT)
    draw.text((80, y + 122), "M.Tech. Data Analytics  \u2022  Department of Computer Applications", font=F_SUB, fill=TEXT_MUTED)
    draw.text((80, y + 150), "National Institute of Technology, Tiruchirappalli", font=F_SUB, fill=TEXT_MUTED)
    draw.text((80, y + 178), "Guide: Dr. P. J. A. Alphonse   \u2022   December 2026", font=F_SMALL, fill=TEXT_MUTED)

    if LOGO.exists():
        with Image.open(LOGO) as im:
            im = im.convert("RGB")
            im.thumbnail((200, 200), Image.Resampling.LANCZOS)
            size = 224
            bg_circle = Image.new("RGB", (size, size), BG_DARK)
            disc = Image.new("RGB", (size, size), (255, 255, 255))
            mask = Image.new("L", (size, size), 0)
            ImageDraw.Draw(mask).ellipse([0, 0, size - 1, size - 1], fill=255)
            ox = (size - im.width) // 2
            oy = (size - im.height) // 2
            disc.paste(im, (ox, oy))
            bg_circle.paste(disc, (0, 0), mask)
            ImageDraw.Draw(bg_circle).ellipse([0, 0, size - 1, size - 1], outline=ACCENT, width=3)
            canvas.paste(bg_circle, (960, 205))

    # Bottom KPI strip above caption bar
    kpis = [
        ("86.28%", "Weapon mAP@50"),
        ("87.23%", "HSEmotion Acc"),
        ("0.7234", "EMOTIC Agg AUC"),
        ("77.16%", "MCOV ROC-AUC"),
        ("100.0%", "SCFD Recall (0 FN)"),
    ]
    kw = (W - 160 - 4 * 16) // 5
    for ki, (val, lbl) in enumerate(kpis):
        x0 = 80 + ki * (kw + 16)
        draw.rounded_rectangle([x0, 520, x0 + kw, 610], radius=10, fill=(30, 41, 59), outline=(56, 189, 248) if ki in (1, 4) else (51, 65, 85), width=2)
        draw.text((x0 + 18, 534), val, font=F_KPI, fill=ACCENT)
        draw.text((x0 + 18, 574), lbl, font=F_KPI_LBL, fill=TEXT_LIGHT)

    draw_header_footer(draw, "OVERVIEW", "Project Walkthrough", caption, idx, total)
    canvas.save(out_png)


def make_image_slide(out_png: Path, section: str, title: str, img_path: Path, caption: str, idx: int, total: int, badge_note: str | None = None) -> None:
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    top_y = 76
    bot_y = H - 92
    if badge_note:
        paste_fit(canvas, img_path, (24, top_y, W - 24, bot_y - 34), pad=10)
        nw = draw.textlength(badge_note, font=F_SMALL)
        draw.text(((W - nw) / 2, bot_y - 24), badge_note, font=F_SMALL, fill=(186, 230, 253))
    else:
        paste_fit(canvas, img_path, (24, top_y, W - 24, bot_y), pad=10)
    draw_header_footer(draw, section, title, caption, idx, total)
    canvas.save(out_png)


def make_video_frame_overlay(out_png: Path, section: str, title: str, telemetry: list[tuple[str, str]], caption: str, idx: int, total: int, single_video: bool = True) -> None:
    """Create RGBA background template where ffmpeg overlays live annotated MP4 clip(s)."""
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    if single_video:
        # Left video slot: (28, 80, 916, 616) -> 888x536; right side panel: telemetry cards
        draw.rounded_rectangle([24, 76, 920, 620], radius=10, fill=(0, 0, 0), outline=(56, 189, 248), width=2)
        draw.text((944, 86), "LIVE PIPELINE TELEMETRY", font=F_BADGE, fill=ACCENT)
        yy = 116
        for k, v in telemetry:
            draw.rounded_rectangle([940, yy, W - 24, yy + 62], radius=8, fill=(30, 41, 59), outline=(51, 65, 85), width=1)
            draw.text((956, yy + 9), k, font=F_SMALL, fill=TEXT_MUTED)
            draw.text((956, yy + 30), v, font=F_BODY_B, fill=TEXT_LIGHT)
            yy += 72
    else:
        # Two video slots side-by-side
        draw.rounded_rectangle([24, 86, 628, 520], radius=10, fill=(0, 0, 0), outline=(34, 197, 94), width=2)
        draw.rounded_rectangle([652, 86, 1256, 520], radius=10, fill=(0, 0, 0), outline=(245, 158, 11), width=2)
        draw.text((38, 534), telemetry[0][0], font=F_BODY_B, fill=(74, 222, 128))
        draw.text((38, 562), telemetry[0][1], font=F_SMALL, fill=TEXT_LIGHT)
        draw.text((666, 534), telemetry[1][0], font=F_BODY_B, fill=ACCENT_WARM)
        draw.text((666, 562), telemetry[1][1], font=F_SMALL, fill=TEXT_LIGHT)
    draw_header_footer(draw, section, title, caption, idx, total)
    canvas.save(out_png)


def make_closing_slide(out_png: Path, idx: int, total: int, caption: str) -> None:
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw_header_footer(draw, "SUMMARY", "Final Results & Deployment Recap", caption, idx, total)

    rows = [
        ("Module 1  \u2022  Weapon Detector (YOLOv8m)", "86.28% mAP@50", "P=88.40%  |  R=79.69%  |  blunt_object=88.43% (2,544 Zenodo imgs)"),
        ("Module 2A  \u2022  HSEmotion enet_b2_8 + Probe", "87.23% Accuracy", "+17.49 pts vs NLPCA-SVM  |  Anger R=86.69%  |  Full RAF-DB=85.95%"),
        ("Module 2B  \u2022  EMOTIC Context Fallback", "28.51% mAP-26", "Agg AUC=0.7234  |  VAD MAE=0.9491 (5,368 test persons, zero face)"),
        ("Module 3  \u2022  Movement (MCOV-F2 SGD-LR)", "77.16% ROC-AUC", "Acc=70.01% @0.50  |  Beats Paper 2 UCSD (67.8%)  |  2,491 windows"),
        ("Module 4  \u2022  300-Clip SCFD End-to-End", "100.00% Recall", "0 FN @0.32  |  Comp AUC=0.8029  |  20,164 person-frames (0 drops)"),
        ("Persistence Rules  \u2022  FAR Reduction", "22.0% \u2013 62.0% FAR", "90.67% R / 77.49% F1 @ top5>=0.85 & mcov>=0.65"),
    ]
    y = 92
    for name, kpi, detail in rows:
        draw.rounded_rectangle([54, y, W - 54, y + 68], radius=9, fill=(30, 41, 59), outline=(51, 65, 85), width=1)
        draw.text((76, y + 12), name, font=F_BODY_B, fill=TEXT_LIGHT)
        draw.text((76, y + 38), detail, font=F_SMALL, fill=TEXT_MUTED)
        kw = draw.textlength(kpi, font=F_BODY_B)
        draw.rounded_rectangle([W - 84 - kw - 24, y + 17, W - 78, y + 51], radius=6, fill=(14, 116, 144))
        draw.text((W - 84 - kw - 12, y + 23), kpi, font=F_BODY_B, fill=(255, 255, 255))
        y += 78

    draw.rounded_rectangle([54, y + 8, W - 54, 622], radius=9, fill=(17, 24, 39), outline=ACCENT, width=1)
    draw.text((76, y + 22), "Deliverables Ready:   16/16 Pytest Passing   \u2022   FastAPI Web Dashboard + CLI   \u2022   34-Page Report (PDF/DOCX)   \u2022   Colab Bundle", font=F_SMALL, fill=(186, 230, 253))
    draw.text((76, y + 46), "GitHub: github.com/Doffcode/Akriti_ProjectPhase1  (main)   \u2022   Strict Zero-Synthetic-Data Policy   \u2022   Thank You!", font=F_SMALL, fill=TEXT_LIGHT)
    canvas.save(out_png)


def audio_duration(mp3_path: Path) -> float:
    res = subprocess.run([FFMPEG, "-i", str(mp3_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for ln in res.stderr.splitlines():
        if "Duration:" in ln:
            ts = ln.split("Duration:")[1].split(",")[0].strip()
            h, m, s = ts.split(":")
            return float(h) * 3600 + float(m) * 60 + float(s)
    return 6.0


def build_scenes() -> list[dict[str, Any]]:
    return [
        {
            "id": "01_intro",
            "kind": "title",
            "section": "OVERVIEW",
            "title": "Project Introduction",
            "caption": "An Intelligent Threat Detection Framework for Smart Surveillance — Akriti Jaiswal (205225004), NIT Tiruchirappalli.",
            "narration": "Hello everyone. This is the complete end-to-end demonstration of An Intelligent Threat Detection Framework for Smart Surveillance, developed by Akriti Jaiswal, Roll Number 205225004, under the guidance of Dr. P. J. A. Alphonse at the Department of Computer Applications, NIT Tiruchirappalli. The system combines Indian-context weapon detection, in-the-wild facial and context-aware emotion recognition, optical-flow violence and stalking analysis, and persistence-gated multi-modal threat fusion.",
        },
        {
            "id": "02_datasets",
            "kind": "image",
            "section": "DATASETS",
            "title": "Zero-Synthetic-Data Real Corpus",
            "img": NB_PLOTS / "cell_03_0.png",
            "badge": "Policy: mosaic = 0.0  |  mixup = 0.0  |  copy_paste = 0.0  |  100% Real Images & Real CCTV Video",
            "caption": "All modules are trained and evaluated strictly on authentic real photographs and real CCTV footage with zero synthetic compositing.",
            "narration": "Every model in this project strictly follows a zero-synthetic-data policy, with mosaic, mixup, and copy-paste augmentations completely disabled. For Module 1 weapons, we curated over eight thousand real training images and two thousand five hundred forty-four held-out Zenodo images covering guns, knives, and Indian blunt objects like lathis and iron rods. For Module 2, we combined five thousand four hundred twenty-seven real CK plus and RAF-DB faces plus the full EMOTIC CVPR 2017 context dataset. For Modules 3 and 4, we evaluated on three hundred real CCTV clips from the Surveillance Camera Fight Dataset, split evenly between normal and violent scenes.",
        },
        {
            "id": "03_architecture",
            "kind": "image",
            "section": "ARCHITECTURE",
            "title": "Four-Tier Modular System Design",
            "img": FIGS / "architecture.png",
            "caption": "Shared YOLOv8n-Pose + BoT-SORT Re-ID tracking feeds three parallel toggleable modules and the Threat Fusion Engine.",
            "narration": "Here is the four-tier decoupled architecture. Instead of running separate human detectors inside each module, a single shared tracking core runs YOLOv8n-Pose with BoT-SORT appearance Re-Identification once per frame. It produces a standardized FrameContext carrying persistent track IDs, seventeen-point skeletons, and quality-gated face crops. Three independent analytical modules consume that context in parallel: Module 1 for weapons, Module 2 for HSEmotion and EMOTIC affect recognition, and Module 3 for motion anomalies, strikes, falls, and stalking. Their outputs converge in Module 4, the Threat Fusion Engine, driving the FastAPI dashboard, CLI, and SQLite evidence store.",
        },
        {
            "id": "04_weapon_fsm",
            "kind": "image",
            "section": "MODULE 1",
            "title": "Weapon Detection & Concealment Lifecycle",
            "img": FIGS / "weapon_fsm.png",
            "caption": "Five-state weapon escalation: Present, Partially Occluded, In-Use, Temporarily Occluded, and Suspected Concealed Carry.",
            "narration": "Module 1 handles Indian-context weapons across three complementary YOLOv8m passes per frame: a full-frame pass at confidence 0.22, plus expanded person and wrist-centric zoom passes at confidence 0.16 to catch small or partially occluded blades and sticks. Detections link to tracked wrists and classify into five operational states: present, partially occluded, actively in use based on wrist speed and arm elevation, temporarily occluded using eighteen-frame track memory, and suspected concealed carry flagged by post-sighting hip reach or asymmetric walking gait.",
        },
        {
            "id": "05_weapon_train",
            "kind": "image",
            "section": "MODULE 1",
            "title": "YOLOv8m Training Convergence (60 V100 Epochs)",
            "img": NB_PLOTS / "cell_05_0.png",
            "caption": "Trained on dual Tesla V100 GPUs for 60 epochs across 8,431 real images — peak validation mAP@50 reached 62.74% at epoch 55.",
            "narration": "These curves show YOLOv8m training convergence across sixty real-data epochs on dual Tesla V100 GPUs. Both box loss and classification loss decrease smoothly without synthetic-augmentation oscillation. Validation mAP at 50 peaks at 62.74 percent at epoch 55, and epoch 60 finishes at 82.72 percent precision and 45.84 percent mAP at 50 to 95.",
        },
        {
            "id": "06_weapon_eval",
            "kind": "image",
            "section": "MODULE 1",
            "title": "Held-Out Weapon Results (2,544 Zenodo Images)",
            "img": NB_PLOTS / "cell_06_0.png",
            "caption": "Overall 86.28% mAP@50, 88.40% precision, and 79.69% recall — blunt_object (lathi/rod) achieved the highest recall (85.27%).",
            "narration": "On the clean held-out Zenodo test split containing 2,544 real images and 2,627 weapon instances, our detector reaches 86.28 percent mAP at 50, 88.40 percent precision, 79.69 percent recall, and 61.92 percent mAP at 50 to 95. Notably, blunt objects covering wooden lathis, sticks, and iron rods achieve the highest recall at 85.27 percent and 88.43 percent mAP at 50, while guns lead precision at 90.36 percent and knives reach 85.08 percent mAP at 50.",
        },
        {
            "id": "07_weapon_live",
            "kind": "image",
            "section": "MODULE 1",
            "title": "Live YOLOv8m Sample Detections",
            "img": NB_PLOTS / "cell_07_0.png",
            "caption": "Live inference on held-out real weapon samples plus biomechanical verification of asymmetric vs. normal walking gait.",
            "narration": "Here we see live YOLOv8m predictions on six held-out real weapon images spanning guns, knives, and blunt objects. Alongside visual boxes, the notebook verifies our biomechanical concealed-carry analyzer, confirming that a pinned-hip asymmetric walker is flagged while a symmetric normal walker passes cleanly without false alarms.",
        },
        {
            "id": "08_expr_upgrade",
            "kind": "image",
            "section": "MODULE 2",
            "title": "HSEmotion Upgrade & EMOTIC Fallback Training",
            "img": NB_PLOTS / "cell_09_0.png",
            "caption": "Module 2 jumped from 69.74% (NLPCA-SVM) to 87.23% (HSEmotion B2 + probe), backed by EMOTIC dual-stream ResNet-18.",
            "narration": "A major upgrade in this project replaced the earlier laboratory-oriented Haar, Gabor, and NLPCA-SVM baseline with a two-tier real-world emotion pipeline. On the left, on the exact same 1,629 held-out real CK plus and RAF-DB faces, accuracy jumped by 17.49 percentage points, from 69.74 percent up to 87.23 percent using HSEmotion EfficientNet-B2 embeddings with a real-data linear probe. On the middle and right, we trained a dual-stream EMOTIC ResNet-18 network combining person body crops with full scene context on 16,001 real EMOTIC instances, achieving 28.51 percent mAP across 26 categories and 0.7234 aggression ROC-AUC on 5,368 held-out test persons with no face required.",
        },
        {
            "id": "09_expr_eval",
            "kind": "image",
            "section": "MODULE 2A",
            "title": "HSEmotion Per-Class Metrics & ROC Curves",
            "img": NB_PLOTS / "cell_10_0.png",
            "caption": "Anger recall rose from 63.61% to 86.69%, fear from 50.00% to 80.43%; One-vs-Rest ROC-AUCs range from 0.969 to 0.990.",
            "narration": "Looking closely at HSEmotion's held-out evaluation, the confusion matrix shows a sharp diagonal across all six emotions. Security-critical anger recall jumped from 63.61 percent to 86.69 percent, and fear recall jumped from 50 percent to 80.43 percent. All six One-vs-Rest ROC curves hug the top-left corner, with AUCs between 0.969 for anger and 0.990 for fear and surprise. On the full 15,339-image RAF-DB wild benchmark, the same probe reaches 85.95 percent accuracy.",
        },
        {
            "id": "10_expr_live",
            "kind": "image",
            "section": "MODULE 2A",
            "title": "Live HSEmotion Face Risk Scoring",
            "img": NB_PLOTS / "cell_11_0.png",
            "caption": "Real-time calibrated emotion probabilities mapped into continuous Aggression and Distress threat priors.",
            "narration": "This slide shows live HSEmotion predictions on real face samples across all six emotions. Each frame produces calibrated probabilities smoothed over a six-frame rolling window per tracked person, mapping anger, disgust, and contempt into a continuous aggression score, and fear plus sadness into a distress score ready for downstream threat fusion.",
        },
        {
            "id": "11_move_features",
            "kind": "image",
            "section": "MODULE 3",
            "title": "GMM Foreground, Optical Flow & MCOV-F2",
            "img": NB_PLOTS / "cell_13_0.png",
            "caption": "Comparing Normal vs. Fight CCTV: MOG2 foreground masks, Gaussian-weighted Lucas-Kanade flow, and 8x8 MCOV covariance.",
            "narration": "Module 3 detects violent crowd motion, strikes, falls, and sustained pedestrian stalking. Following Kumaran and Reddy, frames pass through MOG2 Gaussian Mixture background subtraction and Gaussian-weighted Lucas-Kanade optical flow. An eight-by-eight covariance matrix called MCOV-F2 compactly captures motion coordinates, velocities, and spatial derivatives. Notice the clear contrast between the calm normal CCTV clip on top and the intense fight clip below.",
        },
        {
            "id": "12_move_eval",
            "kind": "image",
            "section": "MODULE 3",
            "title": "MCOV-F2 Held-Out Results (2,491 Windows)",
            "img": NB_PLOTS / "cell_14_0.png",
            "caption": "77.16% ROC-AUC (surpassing Paper 2's UCSD 67.8%), 70.01% accuracy @ 0.50, and 74.73% peak F1 @ 0.30.",
            "narration": "Across 2,491 held-out real surveillance motion windows extracted from SCFD, our MCOV-F2 logistic regression classifier achieves 77.16 percent ROC-AUC, surpassing the published UCSD benchmark of 67.8 percent from the reference paper. Accuracy reaches 70.01 percent at threshold 0.50, peaking at 71.22 percent at 0.40, and F1 peaks at 74.73 percent at 0.30. We configure the runtime threshold at 0.45 to balance sensitivity and stability.",
        },
        {
            "id": "13_move_live",
            "kind": "image",
            "section": "MODULE 3",
            "title": "Live Frame-by-Frame Motion Anomaly Curve",
            "img": NB_PLOTS / "cell_15_0.png",
            "caption": "Real-time MCOV anomaly probability clearly separates violent fight footage from routine normal walking.",
            "narration": "Plotting live frame-by-frame MCOV probability over time shows the red violent fight curve surging far above the 0.45 alert threshold, while the green normal CCTV curve stays well below it. Beyond global motion, pose kinematics monitor limb strike speeds, sudden aspect-ratio falls, and sustained pairwise trailing for stalking detection.",
        },
        {
            "id": "14_fusion_flow",
            "kind": "image",
            "section": "MODULE 4",
            "title": "Fusion Pipeline & Persistence Gating",
            "img": FIGS / "fusion_flow.png",
            "caption": "Weighted fusion (0.45 / 0.35 / 0.20) with 2-frame weapon persistence, cross-module corroboration, and 8s cooldown.",
            "narration": "This flowchart shows how Module 4 integrates all signals per frame. Weights assign 0.45 to weapons, 0.35 to movement, and 0.20 to facial or context emotion, reinforced by cross-module escalation rules. To dampen isolated single-frame low-confidence weapon spikes, persistence gating caps uncorroborated single-frame weapon hits at 0.62 and requires either two consecutive frames, overt high confidence, or corroborating motion or aggression before escalating to CRITICAL. Confirmed alerts clear an eight-second cooldown and save JPEG snapshots, three-second MP4 clips, JSONL logs, and SQLite records.",
        },
        {
            "id": "15_live_abnormal",
            "kind": "video_single",
            "section": "LIVE DEMO",
            "title": "Abnormal CCTV Walkthrough (Full Pipeline)",
            "video": ROOT / "outputs" / "notebook_abnormal_walkthrough.mp4",
            "telemetry": [
                ("Clip / Frames", "real_abnormal_cctv (27f)"),
                ("Mean / Top-5 / Peak", "0.924 / 0.940 / 0.940"),
                ("Threat Level / Incidents", "CRITICAL  |  1 Logged"),
                ("HSEmotion Faces", "86 person-frames"),
                ("EMOTIC Rescued", "19 blurred/turned"),
                ("Tracker Core", "BoT-SORT Re-ID"),
            ],
            "caption": "Real fight CCTV clip showing persistent BoT-SORT IDs, 17-pt skeletons, weapon detections, MCOV, and live HUD.",
            "narration": "Now watch the live full pipeline running on real violent CCTV footage. Notice persistent BoT-SORT tracking IDs, seventeen-point pose skeletons, simultaneous weapon and motion alerts, and the top status bar spiking to CRITICAL at 0.94. During these 27 frames, HSEmotion scored 86 clear facial crops while the EMOTIC body-plus-scene fallback automatically rescued 19 blurred or turned-away person-frames, giving uninterrupted affect coverage.",
        },
        {
            "id": "16_live_normal_toggle",
            "kind": "video_dual",
            "section": "LIVE DEMO",
            "title": "Normal Clip & Standalone Movement-Only Toggle",
            "video_l": ROOT / "outputs" / "notebook_normal_walkthrough.mp4",
            "video_r": ROOT / "outputs" / "notebook_movement_only.mp4",
            "telemetry": [
                ("Normal Clip  (All Modules ON)", "39 frames  |  Mean 0.815  |  Peak 0.940  |  HSEmotion: 66, EMOTIC: 18"),
                ("Movement-Only Toggle  (Modules 1 & 2 OFF)", "Weapon hits = 0  |  Peak = 0.918  |  Pure MCOV + Pose Isolation"),
            ],
            "caption": "Left: real normal CCTV clip (transient ROI weapon candidates explain false alarms). Right: standalone movement-only mode.",
            "narration": "On the left is a real normal CCTV clip running with all modules enabled. Both HSEmotion and EMOTIC stay active, yet occasional low-confidence weapon ROI candidates on benign objects push the peak score to 0.94, illustrating the false-alarm trade-off we analyze next. On the right, toggling Modules 1 and 2 off runs Module 3 completely standalone with zero weapon hits, confirming clean modular isolation.",
        },
        {
            "id": "17_timeline",
            "kind": "image",
            "section": "LIVE DEMO",
            "title": "Synchronized Multi-Modal Threat Timeline",
            "img": NB_PLOTS / "cell_18_0.png",
            "caption": "Per-frame comparison of Abnormal vs. Normal fused threat, MCOV anomaly, pose violence, and weapon detection dots.",
            "narration": "This synchronized timeline compares every frame of the abnormal clip in red against the normal clip in green, overlaid with MCOV motion score, pose violence score, and red scatter markers at weapon detection frames. Color-shaded bands mark the calibrated MEDIUM at 0.32, HIGH at 0.58, and CRITICAL at 0.78 alert zones.",
        },
        {
            "id": "18_combined_300",
            "kind": "image",
            "section": "RESULTS",
            "title": "Refreshed 300-Clip SCFD Benchmark",
            "img": NB_PLOTS / "cell_21_0.png",
            "caption": "100.00% threat recall (0 FN) @ 0.32; Peak AUC 0.6030, Top-5 AUC 0.6452, and Composite AUC 0.8029.",
            "narration": "We re-ran full video-by-video inference across all 300 exact real SCFD CCTV clips using the upgraded HSEmotion plus EMOTIC Module 2 and persistence-gated fusion. At threshold 0.32, the pipeline achieves 100 percent threat recall with zero false negatives. In the center, Top-5 mean ROC-AUC improved to 0.6452, and combining Top-5 score with MCOV peak and violence frame count pushes composite ROC-AUC to 0.8029. On the right, module trigger rates confirm strong separation across weapons, MCOV, pose violence, and expression aggression.",
        },
        {
            "id": "19_routing_persistence",
            "kind": "image",
            "section": "RESULTS",
            "title": "EMOTIC Routing & False-Alarm Reduction",
            "img": NB_PLOTS / "cell_22_0.png",
            "caption": "300 clips scored 20,164 person-frames (31.7% rescued by EMOTIC); persistence rules cut FAR from 99.33% to 22%–62%.",
            "narration": "Here are the two headline engineering takeaways from the 300-clip run. On the left, Module 2 scored 20,164 person-frames with zero blind drops: 13,764 clear faces via HSEmotion, and 6,400 blurred or turned-away detections—nearly 32 percent of all tracks—rescued seamlessly by the EMOTIC context fallback. On the right, multi-signal persistence rules sharply cut normal-clip false alarm rates from 99.33 percent down to 62 percent at 98 percent recall, 43.33 percent at 90.67 percent recall and 77.49 percent F1, and 22 percent at 72.67 percent recall and 75.33 percent accuracy.",
        },
        {
            "id": "20_closing",
            "kind": "closing",
            "section": "SUMMARY",
            "title": "Final Results & Deployment Recap",
            "caption": "16/16 tests pass, FastAPI dashboard & CLI ready, 34-page report built, Colab bundle & GitHub repo updated.",
            "narration": "To summarize: across strictly real datasets with zero synthetic data, Module 1 reached 86.28 percent mAP at 50, Module 2A reached 87.23 percent accuracy with HSEmotion, Module 2B delivered 28.51 percent mAP and 0.7234 aggression AUC with EMOTIC, Module 3 achieved 77.16 percent ROC-AUC on SCFD windows, and the integrated 300-clip pipeline achieved 100 percent threat recall with 0.8029 composite ROC-AUC. Sixteen automated tests pass, the FastAPI dashboard, CLI, 34-page report, Colab bundle, and GitHub repository are all updated and ready. Thank you for watching!",
        },
    ]


async def synth_all_tts(scenes: list[dict[str, Any]]) -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    for sc in scenes:
        mp3 = AUDIO_DIR / f"{sc['id']}.mp3"
        comm = edge_tts.Communicate(sc["narration"], VOICE, rate=RATE)
        await comm.save(str(mp3))
        print(f"TTS ready: {mp3.name} ({audio_duration(mp3):.1f}s)")


def render_segment(sc: dict[str, Any], png_path: Path, mp3_path: Path, seg_mp4: Path) -> float:
    dur = max(4.0, audio_duration(mp3_path) + 0.55)
    kind = sc["kind"]
    if kind in ("title", "image", "closing"):
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(FPS), "-i", str(png_path),
            "-i", str(mp3_path),
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-t", f"{dur:.3f}",
            "-movflags", "+faststart",
            str(seg_mp4),
        ]
    elif kind == "video_single":
        vid = sc["video"]
        # Overlay looping video inside left card (28, 80, width=888, height=536)
        fc = (
            "[1:v]scale=888:536:force_original_aspect_ratio=decrease,"
            "pad=888:536:(ow-iw)/2:(oh-ih)/2:color=black,fps=24[v1];"
            "[0:v][v1]overlay=28:80:shortest=0,format=yuv420p[outv]"
        )
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(FPS), "-i", str(png_path),
            "-stream_loop", "-1", "-i", str(vid),
            "-i", str(mp3_path),
            "-filter_complex", fc,
            "-map", "[outv]", "-map", "2:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-t", f"{dur:.3f}",
            "-movflags", "+faststart",
            str(seg_mp4),
        ]
    else:  # video_dual
        vl, vr = sc["video_l"], sc["video_r"]
        fc = (
            "[1:v]scale=596:426:force_original_aspect_ratio=decrease,"
            "pad=596:426:(ow-iw)/2:(oh-ih)/2:color=black,fps=24[vleft];"
            "[2:v]scale=596:426:force_original_aspect_ratio=decrease,"
            "pad=596:426:(ow-iw)/2:(oh-ih)/2:color=black,fps=24[vright];"
            "[0:v][vleft]overlay=28:90[tmp];"
            "[tmp][vright]overlay=656:90,format=yuv420p[outv]"
        )
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(FPS), "-i", str(png_path),
            "-stream_loop", "-1", "-i", str(vl),
            "-stream_loop", "-1", "-i", str(vr),
            "-i", str(mp3_path),
            "-filter_complex", fc,
            "-map", "[outv]", "-map", "3:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-t", f"{dur:.3f}",
            "-movflags", "+faststart",
            str(seg_mp4),
        ]
    subprocess.run(cmd, check=True)
    return dur


def main() -> None:
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    SEGS_DIR.mkdir(parents=True, exist_ok=True)

    scenes = build_scenes()
    total = len(scenes)

    print(f"1/3 Rendering {total} Full HD slides...")
    slide_paths: list[Path] = []
    for idx, sc in enumerate(scenes):
        png = SLIDES_DIR / f"{sc['id']}.png"
        if sc["kind"] == "title":
            make_title_slide(png, idx, total, sc["caption"])
        elif sc["kind"] == "image":
            make_image_slide(png, sc["section"], sc["title"], sc["img"], sc["caption"], idx, total, sc.get("badge"))
        elif sc["kind"] == "video_single":
            make_video_frame_overlay(png, sc["section"], sc["title"], sc["telemetry"], sc["caption"], idx, total, single_video=True)
        elif sc["kind"] == "video_dual":
            make_video_frame_overlay(png, sc["section"], sc["title"], sc["telemetry"], sc["caption"], idx, total, single_video=False)
        elif sc["kind"] == "closing":
            make_closing_slide(png, idx, total, sc["caption"])
        slide_paths.append(png)

    print(f"2/3 Synthesizing {total} neural voiceover tracks ({VOICE})...")
    asyncio.run(synth_all_tts(scenes))

    print(f"3/3 Encoding {total} video segments & concatenating...")
    seg_files: list[Path] = []
    total_dur = 0.0
    for sc, png in zip(scenes, slide_paths):
        mp3 = AUDIO_DIR / f"{sc['id']}.mp3"
        seg = SEGS_DIR / f"{sc['id']}.mp4"
        d = render_segment(sc, png, mp3, seg)
        total_dur += d
        seg_files.append(seg)
        print(f"  Encoded {seg.name} ({d:.1f}s)")

    concat_txt = WORK / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n", encoding="utf-8")

    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ],
        check=True,
    )
    print(f"\nDONE! {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB, {total_dur / 60:.2f} min / {total_dur:.1f}s)")


if __name__ == "__main__":
    main()

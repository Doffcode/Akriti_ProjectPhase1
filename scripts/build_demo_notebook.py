"""Generate the self-contained, one-click Akriti_Complete_Demonstration.ipynb notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python (Smart Surveillance Framework)",
        "language": "python",
        "name": "akriti-venv",
    }

    cells = [
        md(
            """
# An Intelligent Threat Detection Framework for Smart Surveillance — End-to-End Demonstration (Indian Context)

**Works locally AND on Google Colab (one-click `Runtime -> Run all`):**
- **Local:** Automatically uses `src/`, `weights/`, and `demo_assets/` in this folder — **zero uploads needed**.
- **Google Colab:** Automatically installs `ultralytics`, `PyWavelets`, and `lap`, and loads [akriti_colab_bundle.zip](akriti_colab_bundle.zip) (from `/content/`, Google Drive `MyDrive/Akriti_ProjectPhase1`, or a single one-click file upload prompt).

To test on your own CCTV video, optionally change `CUSTOM_VIDEO_PATH` in **Cell 1**.

### What This Notebook Demonstrates Step-by-Step
1. **Real-Data Audit (Zero Synthetic Data):** Dataset composition across all 3 modules (`16,165` weapon images, `5,427` real facial expression images, `300` real CCTV clips).
2. **Module 1 — Indian-Context Weapon Detector (`YOLOv8s` + Pose Fusion):**
   - Training/validation loss & mAP curves over 50 V100 epochs
   - Clean held-out evaluation (`2,544` images): Confusion Matrix, Per-Class Bar Chart, Precision-Recall & F1-Confidence Curves
   - Live inference on real `gun`, `knife`, and `blunt_object` samples (`WEAPON_PRESENT`, `WEAPON_PARTIALLY_OCCLUDED`, `WEAPON_IN_USE`) + concealed-carry gait asymmetry check
3. **Module 2 — Facial Expression & Aggression Detector (Paper 1: Reddy et al., 2019):**
   - Live Haar Wavelet (`LA`) + Gabor Filter Bank (`4×5`) visualization on a real face
   - Held-out evaluation (`1,629` faces from `CK+` & `RAF-DB`): 6×6 Confusion Matrix, Per-Class P/R/F1, Multi-Class ROC/AUC Curves
   - Live `Paper1EmotionPipeline` predictions & Aggression / Distress scoring
4. **Module 3 — Body Movement, Violence & Following Detector (Paper 2: Kumaran & Reddy, 2021 + Kinematics):**
   - Live `MOG2` GMM foreground + Weighted Lucas–Kanade Optical Flow + $8\\times 8$ `MCOV F2` Covariance Heatmap (Normal vs. Fight CCTV)
   - Held-out evaluation (`300` real CCTV clips): ROC Curve (`AUC = 0.7716`), PR Curve, Confusion Matrix, and Threshold Sensitivity Sweep
   - Live clip-by-clip `MCOV` anomaly curve comparison
5. **Module 4 — Integrated Threat Fusion & End-to-End CCTV Run:**
   - Runs `SurveillancePipeline` (`YOLOv8-Pose + ByteTrack + Weapon + Expression + Movement + ThreatFusionEngine`) live on a real CCTV video
   - Synchronized Multi-Modal Threat Timeline & Annotated Keyframe Gallery + Incident Table
"""
        ),
        code(
            """
# === CELL 1: One-Click Environment Setup & Auto-Discovery (Local + Google Colab) ===
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from IPython.display import display

IN_COLAB = ("google.colab" in sys.modules) or bool(os.environ.get("COLAB_RELEASE_TAG"))

# Auto-install missing packages on Google Colab or fresh Python runtimes
if IN_COLAB:
    needed = [("ultralytics", "ultralytics"), ("pywt", "PyWavelets"), ("lap", "lap")]
    missing = [pkg for mod, pkg in needed if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"Installing Colab dependencies: {missing} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

def _has_project_files(p: Path) -> bool:
    return (p / "src").is_dir() and (p / "weights").is_dir() and (p / "demo_assets").is_dir()

def _find_or_unpack_project() -> Path:
    candidates = [
        Path.cwd(),
        Path.cwd().parent,
        Path("/content/Akriti_ProjectPhase1"),
        Path("/content"),
        Path("/content/drive/MyDrive/Akriti_ProjectPhase1"),
    ]
    for c in candidates:
        if _has_project_files(c):
            return c

    # Check if akriti_colab_bundle.zip is already present in /content or cwd or Drive
    zip_candidates = [
        Path.cwd() / "akriti_colab_bundle.zip",
        Path("/content/akriti_colab_bundle.zip"),
        Path("/content/drive/MyDrive/akriti_colab_bundle.zip"),
    ]
    bundle_zip = next((z for z in zip_candidates if z.exists()), None)

    if bundle_zip is None and IN_COLAB:
        from google.colab import files  # type: ignore
        print("Upload akriti_colab_bundle.zip (~30 MB) once to run everything on Colab:")
        uploaded = files.upload()
        for fname in uploaded:
            if fname.endswith(".zip"):
                bundle_zip = Path.cwd() / fname
                break

    if bundle_zip is not None:
        extract_dir = Path("/content/Akriti_ProjectPhase1") if IN_COLAB else (Path.cwd() / "Akriti_ProjectPhase1")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(extract_dir)
        if _has_project_files(extract_dir):
            return extract_dir

    raise FileNotFoundError(
        "Could not locate src/, weights/, and demo_assets/. "
        "Place Akriti_Complete_Demonstration.ipynb inside Akriti_ProjectPhase1 or upload akriti_colab_bundle.zip."
    )

ROOT = _find_or_unpack_project()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

# Optional: set a local path to any CCTV .mp4/.avi (e.g. "/content/my_cctv.mp4" on Colab)
CUSTOM_VIDEO_PATH = None

from src.core.config import load_config, resolve_device
from src.core.schemas import FrameContext, ThreatLevel, WeaponState
from src.core.video import VideoSource
from src.fusion import SurveillancePipeline
from src.modules.expression import ExpressionDetectorModule, Paper1EmotionPipeline
from src.modules.expression.features import build_gabor_bank, extract_haar_la_features, preprocess_face
from src.modules.movement import MovementDetectorModule
from src.modules.movement.mcov import Paper2MCOVPipeline, compute_weighted_lucas_kanade, extract_roi_feature_samples
from src.modules.weapon import WeaponDetectorModule

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110

cfg = load_config(ROOT / "configs" / "default.yaml")
device = resolve_device("auto")
ASSETS = ROOT / "demo_assets"

print(f"Runtime      : {'Google Colab' if IN_COLAB else 'Local / Jupyter'}")
print(f"Project Root : {ROOT}")
print(f"Compute Dev  : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
print(f"Weapon Wts   : {(ROOT / 'weights/weapon_indian_yolov8.pt').exists()}")
print(f"Expression   : {(ROOT / 'weights/expression_nlpca_svm.joblib').exists()}")
print(f"Movement     : {(ROOT / 'weights/movement_mcov_lr.joblib').exists()}")
print(f"Demo Assets  : {ASSETS.exists()}")
"""
        ),
        md(
            """
## Section 1 — Real-World Dataset Overview (Zero Synthetic Data)

Every model was trained and evaluated strictly on **real-world images and real CCTV footage** (no synthetic/CGI generation and `mosaic=0.0, mixup=0.0, copy_paste=0.0`):
- **Module 1 (Weapons):** Merged `16,165` real images (`10,306` train / `5,859` val) across `gun`, `knife`, and `blunt_object` (stick/bat/rod proxy) from Zenodo *Dangerous Items*, Roboflow CCTV weapons, and Hugging Face `Subh775/WeaponDetection_Grouped`, evaluated cleanly on the `2,544`-image Zenodo held-out split.
- **Module 2 (Expressions — Paper 1):** `5,427` real human faces (`CK+` `927` + `RAF-DB` `4,500`) across 6 basic expressions (`anger`, `disgust`, `fear`, `joy`, `sad`, `surprise`).
- **Module 3 (Movement — Paper 2):** `300` real CCTV clips (`150` normal + `150` fight/abnormal from SCFD).
"""
        ),
        code(
            """
# === CELL 2: Graph 1 — Real Dataset Composition Across All 3 Modules ===
weapon_eval = json.loads((ASSETS / "weapon_eval.json").read_text())
expr_eval = json.loads((ASSETS / "expression_eval.json").read_text())
move_eval = json.loads((ASSETS / "movement_eval.json").read_text())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# 1A: Weapon bounding boxes (Train vs Clean Zenodo Val)
w_classes = ["gun", "knife", "blunt_object"]
tr_boxes = [weapon_eval["dataset_counts"]["train_boxes"][c] for c in w_classes]
va_boxes = [weapon_eval["dataset_counts"]["val_boxes_zenodo"][c] for c in w_classes]
x = np.arange(len(w_classes))
axes[0].bar(x - 0.18, tr_boxes, 0.35, label="Train Boxes (10,306 imgs)", color="#2563eb")
axes[0].bar(x + 0.18, va_boxes, 0.35, label="Clean Zenodo Val (2,544 imgs)", color="#f59e0b")
axes[0].set_xticks(x)
axes[0].set_xticklabels(w_classes)
axes[0].set_title("Module 1: Real Weapon Dataset Boxes")
axes[0].set_ylabel("Annotated Instances")
axes[0].legend(fontsize=8)

# 1B: Facial Expression distribution
emos = expr_eval["emotions"]
e_counts = [expr_eval["dataset_counts"][e] for e in emos]
axes[1].bar(emos, e_counts, color=["#dc2626", "#9333ea", "#ea580c", "#16a34a", "#3b82f6", "#06b6d4"])
axes[1].set_title("Module 2: Real Faces (CK+ & RAF-DB, N=5,427)")
axes[1].set_ylabel("Real Face Images")
axes[1].tick_params(axis="x", rotation=25)

# 1C: Movement CCTV clips
m_labels = ["Normal CCTV", "Abnormal / Fight CCTV"]
m_counts = [move_eval["clip_counts"]["normal"], move_eval["clip_counts"]["abnormal"]]
axes[2].bar(m_labels, m_counts, color=["#22c55e", "#ef4444"])
axes[2].set_title("Module 3: Real CCTV Clips (SCFD, N=300)")
axes[2].set_ylabel("Video Clips")
for i, v in enumerate(m_counts):
    axes[2].text(i, v + 3, str(v), ha="center", fontweight="bold")

plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Section 2 — Module 1: Indian-Context Weapon Detector (`YOLOv8s` + Pose Fusion)

### Metric Guide for Weapon Detection
- **Box / Class / DFL Loss:** Training and validation localization (`box`), classification (`cls`), and Distribution Focal Loss (`dfl`) — downward convergence shows stable learning without overfitting.
- **Precision ($TP / (TP + FP)$):** Share of weapon alerts that are true weapons (high precision prevents false alarms on phones/umbrellas).
- **Recall ($TP / (TP + FN)$):** Share of real weapons caught (critical in security so threats aren't missed).
- **mAP@50 vs. mAP@50-95:** Mean Average Precision at IoU $\\ge 0.50$ (detection hit rate) vs. averaged across IoU $0.50\\text{--}0.95$ (tightness of box fit).
"""
        ),
        code(
            """
# === CELL 3: Graph 2 — 50-Epoch V100 Training & Validation Curves ===
df_w = pd.read_csv(ASSETS / "weapon_results.csv")
df_w.columns = [c.strip() for c in df_w.columns]

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

# Losses
axes[0].plot(df_w["epoch"], df_w["train/box_loss"], label="Train Box Loss", lw=2)
axes[0].plot(df_w["epoch"], df_w["val/box_loss"], label="Val Box Loss", lw=2, ls="--")
axes[0].plot(df_w["epoch"], df_w["train/cls_loss"], label="Train Cls Loss", lw=2)
axes[0].plot(df_w["epoch"], df_w["val/cls_loss"], label="Val Cls Loss", lw=2, ls="--")
axes[0].set_title("YOLOv8s Loss Convergence (50 Epochs on V100)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

# Precision, Recall, mAP
axes[1].plot(df_w["epoch"], df_w["metrics/precision(B)"], label="Precision", lw=2)
axes[1].plot(df_w["epoch"], df_w["metrics/recall(B)"], label="Recall", lw=2)
axes[1].plot(df_w["epoch"], df_w["metrics/mAP50(B)"], label="mAP@50", lw=2.5)
axes[1].plot(df_w["epoch"], df_w["metrics/mAP50-95(B)"], label="mAP@50-95", lw=2)
axes[1].set_title("Validation Metrics Progression Across Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score (0 - 1)")
axes[1].set_ylim(0, 1.0)
axes[1].legend()

plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 4: Graph 3 — Clean Held-Out Weapon Metrics (2,544 Real Zenodo Images) ===
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 3A: Per-class bar chart
classes = ["gun", "knife", "blunt_object"]
metrics_df = pd.DataFrame(weapon_eval["per_class"]).T.loc[classes, ["precision", "recall", "map50", "map50_95"]]
metrics_df.plot(kind="bar", ax=axes[0, 0], rot=0, colormap="viridis")
axes[0, 0].set_title(
    f"Clean Held-Out Per-Class Metrics (Overall mAP@50={weapon_eval['overall']['map50']:.3f})"
)
axes[0, 0].set_ylim(0, 1.05)
axes[0, 0].set_ylabel("Score")
axes[0, 0].legend(["Precision", "Recall", "mAP@50", "mAP@50-95"], loc="lower right")

# 3B: Confusion Matrix (Normalized by True Class)
cm = np.array(weapon_eval["confusion_matrix"], dtype=float)
cm_labels = ["gun", "knife", "blunt_object", "background"]
if cm.size:
    row_sums = cm.sum(axis=0, keepdims=True)  # Ultralytics CM has cols=true, rows=pred
    cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=cm_labels[: cm.shape[1]],
        yticklabels=cm_labels[: cm.shape[0]],
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Normalized Confusion Matrix (Rows=Pred, Cols=True)")
    axes[0, 1].set_xlabel("Ground Truth")
    axes[0, 1].set_ylabel("Predicted")

# 3C & 3D: Precision-Recall and F1-Confidence Curves
curves = weapon_eval.get("curves", {})
if curves:
    px = np.array(curves["x"])
    p_mat = np.array(curves["precision"])
    r_mat = np.array(curves["recall"])
    f1_mat = np.array(curves["f1"])
    colors = ["#2563eb", "#dc2626", "#16a34a"]
    for idx, nm in enumerate(classes):
        axes[1, 0].plot(r_mat[idx], p_mat[idx], lw=2, color=colors[idx], label=f"{nm} (AP@50={weapon_eval['per_class'][nm]['map50']:.3f})")
        axes[1, 1].plot(px, f1_mat[idx], lw=2, color=colors[idx], label=f"{nm} (max F1={f1_mat[idx].max():.2f})")
    axes[1, 0].set_title("Precision-Recall Curve (Trade-off Across Thresholds)")
    axes[1, 0].set_xlabel("Recall")
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()

    axes[1, 1].set_title("F1-Confidence Curve (Optimal Operating Threshold)")
    axes[1, 1].set_xlabel("Confidence Threshold")
    axes[1, 1].set_ylabel("F1 Score")
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].legend()

plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 5: Graph 4 — Live Weapon Inference on Real Held-Out Samples ===
weapon_mod = WeaponDetectorModule(cfg)
sample_imgs = sorted((ASSETS / "weapon_samples").glob("*.jpg"))[:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, img_path in zip(axes.flat, sample_imgs):
    bgr = cv2.imread(str(img_path))
    ctx = FrameContext(frame_idx=0, timestamp_sec=0.0, frame_bgr=bgr, fps=15.0, persons=[])
    weapon_mod.reset()
    dets = weapon_mod.process(ctx)
    vis = bgr.copy()
    for d in dets:
        if d.bbox is not None:
            x1, y1, x2, y2 = d.bbox.as_int_tuple()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(vis, f"{d.label} ({d.conf:.2f})", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    pred_txt = ", ".join(f"{d.label}:{d.conf:.2f}" for d in dets) if dets else "None"
    ax.set_title(f"True: {img_path.stem.rsplit('_', 1)[0]} | Pred: {pred_txt}", fontsize=9.5)
    ax.axis("off")

plt.suptitle("Live YOLOv8s Inference on Real Held-Out Weapon Images", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Section 3 — Module 2: Facial Expression & Aggression Detector (Paper 1: Reddy et al., 2019)

### Pipeline & Metrics Explained
1. **Haar Wavelet (`LA` sub-band):** Extracts global facial structure under varying illumination.
2. **Gabor Filter Bank (`4 scales × 5 orientations = 20 kernels`):** Captures local muscle deformations around eyes, eyebrows, and mouth.
3. **NLPCA (5-layer bottleneck autoencoder) + Weighted Fusion + RBF-SVM:** Reduces dimensionality nonlinearly and classifies 6 expressions.
4. **Surveillance Mapping:** Combines `anger` + `disgust` into **Aggression Score** and `fear` into **Victim Distress Score**.
5. **ROC-AUC per class:** Measures how cleanly the SVM separates each emotion from all others across all probability thresholds (`1.0` = ideal separation).
"""
        ),
        code(
            """
# === CELL 6: Graph 5 — Live Paper 1 Feature Visualization (Haar LA + 4x5 Gabor Bank) ===
sample_face_path = sorted((ASSETS / "expression_samples").glob("anger_*.jpg"))[0]
face_bgr = cv2.imread(str(sample_face_path))
face_norm = preprocess_face(face_bgr)
haar_la = extract_haar_la_features(face_norm).reshape(16, 16)
kernels = build_gabor_bank(scales=4, orientations=5)

fig = plt.figure(figsize=(15, 6.5))
gs = fig.add_gridspec(4, 8, wspace=0.25, hspace=0.35)

ax0 = fig.add_subplot(gs[:2, :2])
ax0.imshow(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
ax0.set_title(f"Real Face ({sample_face_path.name})", fontsize=9)
ax0.axis("off")

ax1 = fig.add_subplot(gs[2:, 0])
ax1.imshow(face_norm, cmap="gray")
ax1.set_title("Equalized 64x64", fontsize=8)
ax1.axis("off")

ax2 = fig.add_subplot(gs[2:, 1])
ax2.imshow(haar_la, cmap="magma")
ax2.set_title("Haar LA (16x16)", fontsize=8)
ax2.axis("off")

# 4 scales x 5 orientations Gabor responses
for s in range(4):
    for o in range(5):
        rk, ik = kernels[s * 5 + o]
        mag = np.sqrt(cv2.filter2D(face_norm, cv2.CV_32F, rk) ** 2 + cv2.filter2D(face_norm, cv2.CV_32F, ik) ** 2)
        axg = fig.add_subplot(gs[s, o + 3])
        axg.imshow(mag, cmap="viridis")
        if s == 0:
            axg.set_title(f"Orient {o+1}", fontsize=8)
        if o == 0:
            axg.set_ylabel(f"Scale {s+1}", fontsize=8)
        axg.set_xticks([])
        axg.set_yticks([])

fig.suptitle("Paper 1 Feature Extraction Live: Global Haar (LA) + Local Gabor (4x5)", fontsize=12, fontweight="bold")
plt.show()
"""
        ),
        code(
            """
# === CELL 7: Graph 6 — Paper 1 Held-Out Evaluation (1,629 Real Faces: CK+ & RAF-DB) ===
emos = expr_eval["emotions"]
cm_e = np.array(expr_eval["confusion_matrix"], dtype=float)
cm_e_norm = cm_e / np.maximum(cm_e.sum(axis=1, keepdims=True), 1.0)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

# 6A: Confusion Matrix
sns.heatmap(cm_e_norm, annot=True, fmt=".2f", cmap="YlOrRd", xticklabels=emos, yticklabels=emos, ax=axes[0])
axes[0].set_title(f"Normalized Confusion Matrix (Acc={expr_eval['accuracy']*100:.2f}%)")
axes[0].set_xlabel("Predicted Emotion")
axes[0].set_ylabel("True Emotion")

# 6B: Per-class Precision / Recall / F1
rep_rows = {
    e: {
        "Precision": expr_eval["classification_report"][e]["precision"],
        "Recall": expr_eval["classification_report"][e]["recall"],
        "F1-Score": expr_eval["classification_report"][e]["f1-score"],
    }
    for e in emos
}
pd.DataFrame(rep_rows).T.plot(kind="bar", ax=axes[1], rot=20)
axes[1].set_title("Per-Emotion Precision, Recall & F1-Score")
axes[1].set_ylim(0, 1.05)
axes[1].legend(loc="lower right", fontsize=8)

# 6C: Multi-class ROC Curves
for e in emos:
    rd = expr_eval["roc_per_class"][e]
    axes[2].plot(rd["fpr"], rd["tpr"], lw=2, label=f"{e} (AUC={rd['auc']:.2f})")
axes[2].plot([0, 1], [0, 1], "k--", lw=1)
axes[2].set_title("One-vs-Rest Multi-Class ROC Curves")
axes[2].set_xlabel("False Positive Rate")
axes[2].set_ylabel("True Positive Rate")
axes[2].legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 8: Graph 7 — Live Expression Inference & Aggression Risk Scoring ===
pipe1 = Paper1EmotionPipeline.load(ROOT / "weights/expression_nlpca_svm.joblib", device=device)
face_samples = [sorted((ASSETS / "expression_samples").glob(f"{e}_*.jpg"))[0] for e in emos]

fig, axes = plt.subplots(2, 6, figsize=(16, 5.8), gridspec_kw={"height_ratios": [1.2, 1.0]})
for idx, fp in enumerate(face_samples):
    bgr = cv2.imread(str(fp))
    probs = pipe1.predict_proba(bgr)
    pred_emo = max(probs.items(), key=lambda kv: kv[1])[0]
    agg = 0.75 * probs.get("anger", 0.0) + 0.25 * probs.get("disgust", 0.0)
    distress = 0.85 * probs.get("fear", 0.0) + 0.15 * probs.get("sad", 0.0)

    axes[0, idx].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    axes[0, idx].set_title(f"True: {emos[idx]}\\nPred: {pred_emo}\\nAgg:{agg:.2f} | Fear:{distress:.2f}", fontsize=8.5)
    axes[0, idx].axis("off")

    vals = [probs[e] for e in emos]
    bar_cols = ["#dc2626" if e == pred_emo else "#64748b" for e in emos]
    axes[1, idx].barh(emos, vals, color=bar_cols)
    axes[1, idx].set_xlim(0, 1.0)
    axes[1, idx].tick_params(axis="both", labelsize=7.5)
    if idx > 0:
        axes[1, idx].set_yticklabels([])

fig.suptitle("Live Paper 1 NLPCA-SVM Predictions & Aggression/Distress Scores on Real Faces", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Section 4 — Module 3: Body Movement, Violence & Following (Paper 2: Kumaran & Reddy, 2021)

### Pipeline & Metrics Explained
1. **GMM (`MOG2`) Foreground Extraction:** Separates moving people/crowds from static CCTV background.
2. **Weighted Lucas–Kanade Optical Flow:** Computes $(U, V)$ pixel velocities across consecutive frames.
3. **Multi-ROI Covariance Descriptor (`MCOV F2`, $8\\times 8$):** Encodes $[y, x, U, V, U_x, U_y, V_x, V_y]$ spatial-temporal correlations into a 36-element upper-triangular covariance vector, scored by **L1-SGD Logistic Regression**.
4. **ROC-AUC & Threshold Sweep:** Evaluates separation between normal and violent/abnormal motion across all probability cutoffs (`ROC-AUC = 0.7716`).
"""
        ),
        code(
            """
# === CELL 9: Graph 8 — Live Paper 2 GMM, Weighted Lucas-Kanade & MCOV Heatmap (Normal vs Fight) ===
def inspect_clip_mcov(clip_path: Path):
    cap = cv2.VideoCapture(str(clip_path))
    gmm = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
    prev_gray = None
    best = None
    for idx in range(25):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (240, 180))
        fg = gmm.apply(small)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and idx >= 8:
            u, v = compute_weighted_lucas_kanade(prev_gray, gray)
            mag = np.sqrt(u * u + v * v)
            samp = extract_roi_feature_samples(u, v, fg, mode="F2")
            cov = np.cov(samp, rowvar=False) if len(samp) > 8 else np.zeros((8, 8))
            best = (small, fg, mag, np.nan_to_num(cov))
        prev_gray = gray
    cap.release()
    return best

norm_vis = inspect_clip_mcov(sorted((ASSETS / "movement_samples").glob("norm_*.mp4"))[0])
abn_vis = inspect_clip_mcov(sorted((ASSETS / "movement_samples").glob("abn_*.mp4"))[0])
f2_names = ["y", "x", "U", "V", "Ux", "Uy", "Vx", "Vy"]

fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for row_idx, (title, vis_tuple) in enumerate([("Normal CCTV Clip", norm_vis), ("Abnormal / Fight CCTV Clip", abn_vis)]):
    small, fg, mag, cov = vis_tuple
    axes[row_idx, 0].imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    axes[row_idx, 0].set_title(f"{title}: Frame")
    axes[row_idx, 0].axis("off")

    axes[row_idx, 1].imshow(fg, cmap="gray")
    axes[row_idx, 1].set_title("GMM (MOG2) Foreground")
    axes[row_idx, 1].axis("off")

    axes[row_idx, 2].imshow(mag, cmap="hot", vmin=0, vmax=max(2.0, float(np.percentile(mag, 99))))
    axes[row_idx, 2].set_title("Weighted LK Optical Flow |V|")
    axes[row_idx, 2].axis("off")

    sns.heatmap(cov, xticklabels=f2_names, yticklabels=f2_names, cmap="coolwarm", center=0, ax=axes[row_idx, 3])
    axes[row_idx, 3].set_title("8x8 MCOV F2 Covariance Matrix")

plt.suptitle("Paper 2 Motion Feature Comparison: Normal vs. Violent CCTV Footage", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 10: Graph 9 — Paper 2 Held-Out Evaluation (300 Real CCTV Clips) ===
fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

# 9A: ROC Curve
rc = move_eval["roc_curve"]
axes[0, 0].plot(rc["fpr"], rc["tpr"], lw=2.5, color="#2563eb", label=f"MCOV-F2 + SGD-LR (AUC={move_eval['roc_auc']:.4f})")
axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0, 0].set_title("ROC Curve (Normal vs. Violent/Abnormal Windows)")
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].legend(loc="lower right")

# 9B: Precision-Recall Curve
pc = move_eval["pr_curve"]
axes[0, 1].plot(pc["recall"], pc["precision"], lw=2.5, color="#16a34a")
axes[0, 1].set_title("Precision-Recall Curve (Abnormal Class)")
axes[0, 1].set_xlabel("Recall")
axes[0, 1].set_ylabel("Precision")
axes[0, 1].set_xlim(0, 1)
axes[0, 1].set_ylim(0, 1.05)

# 9C: Confusion Matrix
cm_m = np.array(move_eval["confusion_matrix"], dtype=float)
cm_m_norm = cm_m / np.maximum(cm_m.sum(axis=1, keepdims=True), 1.0)
sns.heatmap(cm_m_norm, annot=True, fmt=".2f", cmap="Purples", xticklabels=["Normal", "Abnormal"], yticklabels=["Normal", "Abnormal"], ax=axes[1, 0])
axes[1, 0].set_title(f"Confusion Matrix (Acc={move_eval['accuracy']*100:.2f}% @ 0.5)")
axes[1, 0].set_xlabel("Predicted")
axes[1, 0].set_ylabel("True")

# 9D: Threshold Sweep
tsw = move_eval["threshold_sweep"]
axes[1, 1].plot(tsw["thresholds"], tsw["accuracy"], "o-", lw=2, label="Accuracy")
axes[1, 1].plot(tsw["thresholds"], tsw["f1"], "s-", lw=2, label="F1-Score")
axes[1, 1].axvline(0.62, color="#ef4444", ls="--", label="Config Alert Threshold (0.62)")
axes[1, 1].set_title("Decision Threshold Sensitivity Curve")
axes[1, 1].set_xlabel("MCOV Probability Threshold")
axes[1, 1].set_ylabel("Score")
axes[1, 1].legend()

plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 11: Graph 10 — Live MCOV Anomaly Curve Comparison (Normal vs Fight Clip) ===
def score_clip_mcov(clip_path: Path):
    mod = MovementDetectorModule(cfg)
    mod.reset()
    times, scores = [], []
    with VideoSource(str(clip_path), target_fps=15.0, max_width=640) as vs:
        for fidx, ts, frame in vs.frames():
            ctx = FrameContext(frame_idx=fidx, timestamp_sec=ts, frame_bgr=frame, fps=vs.effective_fps, persons=[])
            res = mod.process(ctx)
            times.append(ts)
            scores.append(res.mcov_global_score)
    return times, scores

t_norm, s_norm = score_clip_mcov(sorted((ASSETS / "movement_samples").glob("norm_*.mp4"))[0])
t_abn, s_abn = score_clip_mcov(sorted((ASSETS / "movement_samples").glob("abn_*.mp4"))[0])

plt.figure(figsize=(12, 4.2))
plt.plot(t_norm, s_norm, lw=2.2, color="#22c55e", label=f"Normal Clip (mean={np.mean(s_norm):.2f})")
plt.plot(t_abn, s_abn, lw=2.2, color="#ef4444", label=f"Fight/Abnormal Clip (mean={np.mean(s_abn):.2f})")
plt.axhline(cfg["modules"]["movement"]["mcov_anomaly_threshold"], color="#f59e0b", ls="--", label="MCOV Alert Threshold (0.62)")
plt.title("Live Frame-by-Frame Paper 2 MCOV Anomaly Score: Normal vs. Violent CCTV Clip")
plt.xlabel("Video Time (seconds)")
plt.ylabel("MCOV Abnormal Probability")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Section 5 — Module 4: Full Integrated Surveillance Run & Threat Fusion Dashboard

Now we run the **entire integrated pipeline** (`PersonTrackerPose` + `WeaponDetectorModule` + `ExpressionDetectorModule` + `MovementDetectorModule` + `ThreatFusionEngine`) on a real CCTV video (or your `CUSTOM_VIDEO_PATH` if set in Cell 1) and plot:
- **Graph 11:** Synchronized multi-modal threat timeline (`threat_score`, `MCOV` score, `Pose Violence` peak, `Weapon` hits, `Following` hits, and `CRITICAL` / `HIGH` / `MEDIUM` zones).
- **Graph 12:** Key annotated CCTV frames showing bounding boxes, persistent ByteTrack IDs, 17-point skeletons, weapon state labels, and HUD overlay + Incident table.
"""
        ),
        code(
            """
# === CELL 12: Live End-to-End Pipeline Execution on Real CCTV Video ===
target_video = Path(CUSTOM_VIDEO_PATH) if CUSTOM_VIDEO_PATH else sorted((ASSETS / "movement_samples").glob("abn_*.mp4"))[0]
print(f"Running full integrated pipeline on: {target_video}")

os.chdir(ROOT)
pipeline = SurveillancePipeline(cfg)
pipeline.reset()

out_mp4 = ROOT / "outputs" / "notebook_demo_annotated.mp4"
out_mp4.parent.mkdir(parents=True, exist_ok=True)
writer = None

timeline_rows = []
keyframes = []
incidents = []

with VideoSource(str(target_video), target_fps=15.0, max_width=1280) as vs:
    for fidx, ts, frame in vs.frames():
        res, ann = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)
        if writer is None:
            h, w = ann.shape[:2]
            writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, vs.effective_fps), (w, h))
        writer.write(ann)

        max_pose_v = max(res.movement.person_violence_scores.values(), default=0.0)
        max_agg = max((e.aggression_score for e in res.expressions if e.quality_ok), default=0.0)
        timeline_rows.append(
            {
                "frame": fidx,
                "time_s": ts,
                "threat_score": res.threat_score,
                "threat_level": res.threat_level.value,
                "mcov_score": res.movement.mcov_global_score,
                "pose_violence": max_pose_v,
                "aggression": max_agg,
                "weapons_n": len(res.weapons),
                "following_n": len(res.movement.following_events),
                "persons_n": res.persons_count,
                "reasons": " | ".join(res.active_reasons),
            }
        )
        if res.incident is not None:
            incidents.append(res.incident.to_dict())
            keyframes.append((fidx, ts, res.threat_level.value, res.threat_score, ann.copy()))
        elif fidx in (5, 15, 25, 35) and len(keyframes) < 6:
            keyframes.append((fidx, ts, res.threat_level.value, res.threat_score, ann.copy()))

if writer is not None:
    writer.release()

df_tl = pd.DataFrame(timeline_rows)
print(f"Processed {len(df_tl)} frames | Peak Threat: {df_tl['threat_score'].max():.3f} | Incidents Logged: {len(incidents)}")
print(f"Saved annotated video to: {out_mp4}")
"""
        ),
        code(
            """
# === CELL 13: Graph 11 — Synchronized Multi-Modal Threat Fusion Timeline ===
fig, ax = plt.subplots(figsize=(14, 4.8))
ax.axhspan(0.82, 1.05, color="#ef4444", alpha=0.10, label="CRITICAL Zone (>=0.82)")
ax.axhspan(0.65, 0.82, color="#f97316", alpha=0.10, label="HIGH Zone (>=0.65)")
ax.axhspan(0.40, 0.65, color="#f59e0b", alpha=0.10, label="MEDIUM Zone (>=0.40)")

ax.plot(df_tl["time_s"], df_tl["threat_score"], lw=2.8, color="#dc2626", label="Fused Threat Score")
ax.plot(df_tl["time_s"], df_tl["mcov_score"], lw=1.8, color="#2563eb", ls="--", label="Paper 2 MCOV Score")
ax.plot(df_tl["time_s"], df_tl["pose_violence"], lw=1.8, color="#7c3aed", ls=":", label="Pose Violence Score")

w_hits = df_tl[df_tl["weapons_n"] > 0]
if not w_hits.empty:
    ax.scatter(w_hits["time_s"], w_hits["threat_score"], color="#991b1b", s=65, zorder=5, label="Weapon Detection Frame")

ax.set_title("End-to-End Multi-Modal Threat Fusion Timeline (Real CCTV Video)")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Risk Score (0 - 1)")
ax.set_ylim(0, 1.05)
ax.legend(loc="upper right", ncol=2, fontsize=8.5)
plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 14: Graph 12 — Annotated Keyframes & Incident Report Table ===
show_kf = keyframes[:6]
if show_kf:
    cols = min(3, len(show_kf))
    rows = (len(show_kf) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.8 * rows))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, (fidx, ts, lvl, sc, img_bgr) in zip(axes_arr, show_kf):
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Frame {fidx} (t={ts:.2f}s) | {lvl} ({sc:.2f})", fontsize=10)
        ax.axis("off")
    for ax in axes_arr[len(show_kf):]:
        ax.axis("off")
    plt.suptitle("Annotated Surveillance Keyframes (Tracking + Pose + Weapon + Threat HUD)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.show()

if incidents:
    display(pd.DataFrame(incidents)[["event_id", "timestamp_sec", "frame_idx", "threat_level", "score", "track_ids", "categories", "reasons"]])
else:
    display(df_tl[df_tl["threat_score"] >= 0.40].head(10))
"""
        ),
    ]

    nb["cells"] = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    print(f"Wrote notebook to {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parents[1] / "Akriti_Complete_Demonstration.ipynb")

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
# An Intelligent Threat Detection Framework for Smart Surveillance — End-to-End Demonstration

**Candidate:** Akriti Jaiswal (Roll No. **205225004**) · **Department of Computer Applications, NIT Tiruchirappalli**

**Works locally AND on Google Colab (one-click `Runtime -> Run all`):**
- **Local:** Automatically uses `src/`, `weights/`, `demo_assets/`, `samples/`, and `outputs/` in the repository — **zero uploads needed**.
- **Google Colab:** Automatically installs `ultralytics`, `PyWavelets`, `lap`, `emotiefflib`, and `onnxruntime`, and loads `akriti_colab_bundle.zip` (from `/content/`, Google Drive `MyDrive/Akriti_ProjectPhase1`, or a one-click upload prompt).

To test on your own CCTV video, set `CUSTOM_VIDEO_PATH` in **Cell 1**.

### Pipeline & Improvements Covered
1. **Strict Zero-Synthetic-Data Real Corpus:** Retrained end-to-end on Tesla V100 GPUs using exclusively real photographs and real CCTV video (`mosaic=0.0`, `mixup=0.0`, `copy_paste=0.0`).
2. **Module 1 — Indian-Context Weapon Detector (`YOLOv8m` + Pose Fusion):**
   - Training/validation convergence curves over 60 V100 epochs
   - Clean held-out Zenodo evaluation (`2,544` images): Per-Class Bar Chart, Confusion Matrix, Precision-Recall & F1-Confidence Curves
   - Live inference on real `gun`, `knife`, and `blunt_object` (*lathi*/rod) samples + kinematic `WEAPON_IN_USE` & concealed-carry gait asymmetry verification
3. **Module 2 — Facial Expression & Context Emotion Detector (HSEmotion + EMOTIC Fallback):**
   - Primary clear-face backbone: **HSEmotion (`enet_b2_8`, Savchenko, 2021)** + real-data linear probe, compared directly against the prior **NLPCA-SVM (Reddy et al., 2019)** baseline on the exact same `1,629` held-out real faces
   - CCTV fallback stream: **EMOTIC (Kosti et al., 2020)** dual-stream `ResNet-18` (body + full scene context) predicting 26 emotions + continuous VAD whenever the face quality gate rejects a crop
   - Live `HSEmotion` predictions & calibrated Aggression / Distress scoring
4. **Module 3 — Body Movement, Violence & Following Detector (Paper 2: Kumaran & Reddy, 2021 + Kinematics):**
   - Live `MOG2` GMM foreground + Weighted Lucas–Kanade Optical Flow + $8\\times 8$ `MCOV F2` Covariance Heatmap (Normal vs. Fight CCTV)
   - Held-out `SCFD` evaluation (`300` real CCTV clips): ROC Curve, PR Curve, Confusion Matrix, and Threshold Sweep (`threshold = 0.45`)
   - Live frame-by-frame `MCOV` anomaly curve comparison
5. **Module 4 — Integrated Threat Fusion with BoT-SORT Re-ID & Persistence Gating:**
   - Runs `SurveillancePipeline` (`YOLOv8n-Pose` + **BoT-SORT Re-ID** + Weapon + HSEmotion/EMOTIC + Movement + persistence-gated `ThreatFusionEngine`) on real Abnormal & Normal CCTV clips (`medium=0.32`, `high=0.58`, `critical=0.78`, `weapon_in_use_confirm_frames=2`, `incident_confirm_frames=2`)
   - Demonstrates synchronized Multi-Modal Threat Timeline, Annotated Keyframes, live `hsemotion` vs. `emotic_context` routing counts, and Standalone Module Toggling
6. **Refreshed Combined 300-Clip SCFD Benchmark & Persistence Analysis:**
   - Full `outputs/combined_benchmark.json` confusion matrix, **Peak vs. Top-5 vs. Composite ROC curves**, per-module trigger rates, **`hsemotion` vs. `emotic_context` 300-clip routing chart (`20,164` person-frames)**, and multi-signal persistence operating points (`FAR` `99.33% → 22.00%–62.00%`)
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

if IN_COLAB:
    needed = [
        ("ultralytics", "ultralytics"),
        ("pywt", "PyWavelets"),
        ("lap", "lap"),
        ("emotiefflib", "emotiefflib"),
        ("onnxruntime", "onnxruntime"),
    ]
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

    zip_candidates = [
        Path.cwd() / "akriti_colab_bundle.zip",
        Path("/content/akriti_colab_bundle.zip"),
        Path("/content/drive/MyDrive/akriti_colab_bundle.zip"),
    ]
    bundle_zip = next((z for z in zip_candidates if z.exists()), None)

    if bundle_zip is None and IN_COLAB:
        from google.colab import files  # type: ignore
        print("Upload akriti_colab_bundle.zip once to run everything on Colab:")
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

# Optional: set a local path to any custom CCTV .mp4/.avi
CUSTOM_VIDEO_PATH = None

from src.core.config import load_config, resolve_device
from src.core.schemas import BBox, FrameContext, Keypoints, TrackedPerson, ThreatLevel, WeaponState
from src.core.video import VideoSource
from src.fusion import SurveillancePipeline
from src.modules.expression import ExpressionDetectorModule, HSEmotionBackend
from src.modules.movement import MovementDetectorModule
from src.modules.movement.mcov import Paper2MCOVPipeline, compute_weighted_lucas_kanade, extract_roi_feature_samples
from src.modules.weapon import WeaponDetectorModule
from src.modules.weapon.concealed import ConcealedWeaponCueAnalyzer

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110

cfg = load_config(ROOT / "configs" / "default.yaml")
device = resolve_device("auto")
ASSETS = ROOT / "demo_assets"

fusion_th = cfg["fusion"]["thresholds"]
w_cfg = cfg["modules"]["weapon"]
m_cfg = cfg["modules"]["movement"]
e_cfg = cfg["modules"]["expression"]

print(f"Runtime       : {'Google Colab' if IN_COLAB else 'Local / Jupyter'}")
print(f"Project Root  : {ROOT}")
print(f"Compute Dev   : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
print(f"Tracker       : {cfg['core']['tracker_config']} (person_conf={cfg['core']['person_conf']})")
print(f"Weapon Wts    : {(ROOT / 'weights/weapon_indian_yolov8.pt').exists()} (conf={w_cfg['conf_threshold']}, roi={w_cfg['partial_occlusion_conf']})")
print(f"Expression    : backend={e_cfg['backend']} ({e_cfg.get('model_name')}) | probe={(ROOT / e_cfg.get('calibration_path', '')).exists()} | emotic_fb={(ROOT / e_cfg.get('emotic_fallback', {}).get('weights_path', '')).exists()}")
print(f"Movement      : {(ROOT / 'weights/movement_mcov_lr.joblib').exists()} (mcov_thresh={m_cfg['mcov_anomaly_threshold']})")
print(f"Fusion Thresh : MEDIUM={fusion_th['medium']}, HIGH={fusion_th['high']}, CRITICAL={fusion_th['critical']} | persistence={cfg['fusion'].get('persistence', {}).get('enabled', False)}")
"""
        ),
        md(
            """
## Section 1 — Real-World Dataset Overview (Zero Synthetic Data)

Every model was trained and benchmarked strictly on **real-world photographs and real CCTV video** with synthetic compositing augmentations disabled (`mosaic=0.0, mixup=0.0, copy_paste=0.0`):
- **Module 1 (Weapons):** Real `gun`, `knife`, and `blunt_object` (*lathi*, wooden stick, iron rod, bat) imagery across clean training/validation splits and the `2,544`-image Zenodo held-out split.
- **Module 2a (Primary Clear-Face — HSEmotion):** `5,427` real human faces (`CK+` `927` + `RAF-DB` `4,500`) across 6 expressions (`anger`, `disgust`, `fear`, `joy`, `sad`, `surprise`) + `15,339` real `RAF-DB` benchmark.
- **Module 2b (Context Fallback — EMOTIC CVPR 2017):** `16,001` train / `2,397` val / `5,369` test real person instances across 26 multi-label emotions + continuous Valence/Arousal/Dominance (VAD).
- **Module 3 & 4 (Movement & Combined Evaluation):** `300` real CCTV clips (`150` normal + `150` fight/abnormal from SCFD/SCVD).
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
tr_img_n = weapon_eval["dataset_counts"].get("train_images", 0)
va_img_n = weapon_eval["dataset_counts"].get("clean_zenodo_val", weapon_eval.get("images", 2544))
x = np.arange(len(w_classes))
axes[0].bar(x - 0.18, tr_boxes, 0.35, label=f"Train Boxes ({tr_img_n:,} imgs)", color="#2563eb")
axes[0].bar(x + 0.18, va_boxes, 0.35, label=f"Held-Out Zenodo ({va_img_n:,} imgs)", color="#f59e0b")
axes[0].set_xticks(x)
axes[0].set_xticklabels(w_classes)
axes[0].set_title("Module 1: Real Weapon Dataset Instances")
axes[0].set_ylabel("Annotated Instances")
axes[0].legend(fontsize=8)

# 1B: Facial Expression distribution
emos = expr_eval["emotions"]
e_counts = [expr_eval["dataset_counts"][e] for e in emos]
axes[1].bar(emos, e_counts, color=["#dc2626", "#9333ea", "#ea580c", "#16a34a", "#3b82f6", "#06b6d4"])
axes[1].set_title(f"Module 2: Real Faces (CK+ & RAF-DB, N={sum(e_counts):,})")
axes[1].set_ylabel("Real Face Images")
axes[1].tick_params(axis="x", rotation=25)

# 1C: Movement CCTV clips
m_labels = ["Normal CCTV", "Abnormal / Fight CCTV"]
m_counts = [move_eval["clip_counts"]["normal"], move_eval["clip_counts"]["abnormal"]]
axes[2].bar(m_labels, m_counts, color=["#22c55e", "#ef4444"])
axes[2].set_title(f"Module 3: Real CCTV Clips (SCFD, N={sum(m_counts)})")
axes[2].set_ylabel("Video Clips")
for i, v in enumerate(m_counts):
    axes[2].text(i, v + 3, str(v), ha="center", fontweight="bold")

plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Section 2 — Module 1: Indian-Context Weapon Detector (`YOLOv8m` + Pose Fusion)

### Metric & Operational State Guide
- **Precision vs. Recall:** Precision measures how often a weapon alert is genuine; Recall measures how many real weapons are caught (minimizing false negatives).
- **mAP@50 vs. mAP@50-95:** Mean Average Precision at $\\text{IoU} \\ge 0.50$ versus averaged across $0.50\\text{--}0.95$.
- **Five Operational States:** Distinguishes overt `WEAPON_PRESENT`, zoomed `WEAPON_PARTIALLY_OCCLUDED`, kinematic `WEAPON_IN_USE` (`wrist_vel >= 0.45 bh/s` or `arm_elev >= 48 deg`), track-persisted `TEMPORARILY_OCCLUDED` (18-frame memory), and post-sighting or gait-asymmetry `SUSPECTED_CONCEALED_WEAPON`.
"""
        ),
        code(
            """
# === CELL 3: Graph 2 — V100 Weapon Training & Validation Curves ===
df_w = pd.read_csv(ASSETS / "weapon_results.csv")
df_w.columns = [c.strip() for c in df_w.columns]
n_ep = int(df_w["epoch"].max())

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

axes[0].plot(df_w["epoch"], df_w["train/box_loss"], label="Train Box Loss", lw=2)
axes[0].plot(df_w["epoch"], df_w["val/box_loss"], label="Val Box Loss", lw=2, ls="--")
axes[0].plot(df_w["epoch"], df_w["train/cls_loss"], label="Train Cls Loss", lw=2)
axes[0].plot(df_w["epoch"], df_w["val/cls_loss"], label="Val Cls Loss", lw=2, ls="--")
axes[0].set_title(f"YOLOv8m Loss Convergence ({n_ep} Epochs on Tesla V100)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(df_w["epoch"], df_w["metrics/precision(B)"], label="Precision", lw=2)
axes[1].plot(df_w["epoch"], df_w["metrics/recall(B)"], label="Recall", lw=2)
axes[1].plot(df_w["epoch"], df_w["metrics/mAP50(B)"], label="mAP@50", lw=2.5)
axes[1].plot(df_w["epoch"], df_w["metrics/mAP50-95(B)"], label="mAP@50-95", lw=2)
axes[1].set_title(f"Validation Metrics Progression (Peak mAP@50={df_w['metrics/mAP50(B)'].max():.3f})")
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

classes = ["gun", "knife", "blunt_object"]
metrics_df = pd.DataFrame(weapon_eval["per_class"]).T.loc[classes, ["precision", "recall", "map50", "map50_95"]]
metrics_df.plot(kind="bar", ax=axes[0, 0], rot=0, colormap="viridis")
axes[0, 0].set_title(
    f"Clean Held-Out Per-Class Metrics (Overall mAP@50={weapon_eval['overall']['map50']:.3f})"
)
axes[0, 0].set_ylim(0, 1.05)
axes[0, 0].set_ylabel("Score")
axes[0, 0].legend(["Precision", "Recall", "mAP@50", "mAP@50-95"], loc="lower right")

cm = np.array(weapon_eval["confusion_matrix"], dtype=float)
cm_labels = ["gun", "knife", "blunt_object", "background"]
if cm.size:
    row_sums = cm.sum(axis=0, keepdims=True)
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
    axes[1, 0].set_title("Precision-Recall Curve")
    axes[1, 0].set_xlabel("Recall")
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()

    axes[1, 1].set_title("F1-Confidence Curve (Active Thresholds Marked)")
    axes[1, 1].axvline(w_cfg["conf_threshold"], color="#111827", ls="--", label=f"Full-frame ({w_cfg['conf_threshold']})")
    axes[1, 1].axvline(w_cfg["partial_occlusion_conf"], color="#f59e0b", ls=":", label=f"ROI zoom ({w_cfg['partial_occlusion_conf']})")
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
# === CELL 5: Graph 4 — Live YOLOv8m Inference & Concealed-Carry Gait Verification ===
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
            cv2.putText(vis, f"{d.state.value}:{d.label} ({d.conf:.2f})", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255), 2)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    pred_txt = ", ".join(f"{d.label}:{d.conf:.2f}" for d in dets) if dets else "None"
    ax.set_title(f"True: {img_path.stem.rsplit('_', 1)[0]} | Pred: {pred_txt}", fontsize=9.5)
    ax.axis("off")

plt.suptitle("Live Retrained YOLOv8m Inference on Real Held-Out Weapon Samples", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# Biomechanical Concealed-Carry Check (Pinned-Hip Asymmetric Walker vs Normal Walker)
import math as _m
asym_chk = ConcealedWeaponCueAnalyzer(
    history_window=30,
    gait_asymmetry_ratio=w_cfg["concealed_flag"]["gait_asymmetry_ratio"],
    min_walking_hip_disp=w_cfg["concealed_flag"]["min_walking_hip_displacement"],
    waist_reach_frames=w_cfg["concealed_flag"]["waist_reach_frames"],
)
norm_chk = ConcealedWeaponCueAnalyzer(
    history_window=30,
    gait_asymmetry_ratio=w_cfg["concealed_flag"]["gait_asymmetry_ratio"],
    min_walking_hip_disp=w_cfg["concealed_flag"]["min_walking_hip_displacement"],
    waist_reach_frames=w_cfg["concealed_flag"]["waist_reach_frames"],
)
asym_hit, sym_hit = None, None
for t in range(25):
    cx = 100.0 + t * 4.0
    a1 = np.zeros((17, 3), dtype=np.float32)
    a1[11], a1[12] = [cx - 10, 200.0, 0.9], [cx + 10, 200.0, 0.9]
    a1[9], a1[10] = [cx - 18 + 30.0 * _m.sin(t * 0.6), 200.0, 0.9], [cx + 10, 201.0, 0.9]
    f1, c1, cues1 = asym_chk.update_and_check(TrackedPerson(track_id=1, bbox=BBox(cx - 30, 100, cx + 30, 300), conf=0.9, keypoints=Keypoints(a1)))
    if f1 and asym_hit is None:
        asym_hit = (t, c1, cues1)

    a2 = np.zeros((17, 3), dtype=np.float32)
    a2[11], a2[12] = [cx - 10, 200.0, 0.9], [cx + 10, 200.0, 0.9]
    a2[9], a2[10] = [cx - 18 + 25.0 * _m.sin(t * 0.6), 195.0, 0.9], [cx + 18 - 25.0 * _m.sin(t * 0.6), 195.0, 0.9]
    f2, c2, cues2 = norm_chk.update_and_check(TrackedPerson(track_id=2, bbox=BBox(cx - 30, 100, cx + 30, 300), conf=0.9, keypoints=Keypoints(a2)))
    if f2 and sym_hit is None:
        sym_hit = (t, c2, cues2)

print(f"Concealed-Carry Gait Check -> Pinned-hip walker flagged: {asym_hit} | Symmetric normal walker flagged: {sym_hit}")
"""
        ),
        md(
            """
## Section 3 — Module 2: HSEmotion (Savchenko, 2021) + EMOTIC Context Fallback (Kosti et al., 2020)

1. **Primary Clear-Face Stream (`HSEmotion`):** Pretrained `enet_b2_8` ONNX backbone (VGGFace2 → real AffectNet 8-class) + L2-regularized `LogisticRegression` probe trained strictly on the `3,798` real training faces.
2. **CCTV Fallback Stream (`EMOTIC`):** Dual-stream `ResNet-18` (person body crop + full-frame scene context) predicting 26 discrete emotion probabilities and continuous VAD whenever a face fails resolution, sharpness, or pose quality gating.
3. **Rolling Risk Mapping:** Smooths per-track scores over `6` frames (`aggression_threshold = 0.42`, `distress_threshold = 0.42`).
"""
        ),
        code(
            """
# === CELL 6: Graph 5 — Module 2 Upgrade Comparison & EMOTIC Context Fallback Convergence ===
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

# 5A: Baseline comparison on exact same 1,629 held-out real faces
bl = expr_eval.get("comparison_baselines", {})
bl_items = [
    ("NLPCA-SVM\\n(Reddy 2019)", bl.get("previous_nlpca_svm", {}).get("accuracy", 0.6974) * 100),
    ("HSEmotion B2\\n(Zero-Shot)", bl.get("hsemotion_zeroshot_enet_b2_8", {}).get("accuracy", 0.6980) * 100),
    ("HSEmotion B0\\n(Zero-Shot)", bl.get("hsemotion_zeroshot_enet_b0_8_best_vgaf", {}).get("accuracy", 0.7250) * 100),
    ("HSEmotion B2\\n(+Real Probe)", expr_eval["accuracy"] * 100),
]
b_names, b_vals = zip(*bl_items)
b_cols = ["#94a3b8", "#60a5fa", "#3b82f6", "#16a34a"]
axes[0].bar(b_names, b_vals, color=b_cols)
axes[0].set_ylim(50, 100)
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_title("Same 1,629 Held-Out Real Faces")
for i, v in enumerate(b_vals):
    axes[0].text(i, v + 1.0, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9)

# 5B & 5C: EMOTIC validation convergence + held-out AP
emotic_path = ASSETS / "emotic_eval.json"
if emotic_path.exists():
    emotic_eval = json.loads(emotic_path.read_text())
    eh = emotic_eval["history"]
    eps = [h["epoch"] for h in eh]
    axes[1].plot(eps, [h["val_map_26"] * 100 for h in eh], "o-", lw=2, label="Val mAP-26 (%)")
    ax1r = axes[1].twinx()
    ax1r.plot(eps, [h["val_agg_auc"] for h in eh], "s--", color="#dc2626", lw=1.6, label="Aggression AUC")
    ax1r.plot(eps, [h["val_dist_auc"] for h in eh], "^:", color="#7c3aed", lw=1.6, label="Distress AUC")
    ax1r.set_ylim(0.5, 0.9)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP-26 (%)")
    ax1r.set_ylabel("ROC-AUC")
    axes[1].set_title("EMOTIC Dual-Stream Convergence")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax1r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.5)

    pap = emotic_eval["test_metrics"]["per_category_ap"]
    focus = [c for c in ["Anger", "Annoyance", "Disapproval", "Fear", "Sadness", "Suffering", "Pain", "Happiness", "Engagement"] if c in pap]
    fvals = [pap[c] * 100 for c in focus]
    fcols = ["#dc2626" if c in ("Anger", "Annoyance", "Disapproval") else "#7c3aed" if c in ("Fear", "Sadness", "Suffering", "Pain") else "#2563eb" for c in focus]
    axes[2].barh(focus[::-1], fvals[::-1], color=fcols[::-1])
    axes[2].set_xlabel("Test Average Precision (%)")
    axes[2].set_title(f"EMOTIC Held-Out AP (mAP26={emotic_eval['test_metrics']['mean_ap_26']*100:.2f}%)")
else:
    axes[1].text(0.5, 0.5, "emotic_eval.json not found", ha="center", va="center")
    axes[2].text(0.5, 0.5, "Run training.train_emotic_context", ha="center", va="center")

plt.suptitle("Module 2 Upgrade: HSEmotion Accuracy Jump & EMOTIC Context Fallback", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 7: Graph 6 — HSEmotion Held-Out Evaluation (CK+ & RAF-DB Test Split) ===
emos = expr_eval["emotions"]
cm_e = np.array(expr_eval["confusion_matrix"], dtype=float)
cm_e_norm = cm_e / np.maximum(cm_e.sum(axis=1, keepdims=True), 1.0)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

sns.heatmap(cm_e_norm, annot=True, fmt=".2f", cmap="YlOrRd", xticklabels=emos, yticklabels=emos, ax=axes[0])
axes[0].set_title(f"Normalized Confusion Matrix (Acc={expr_eval['accuracy']*100:.2f}%)")
axes[0].set_xlabel("Predicted Emotion")
axes[0].set_ylabel("True Emotion")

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
# === CELL 8: Graph 7 — Live HSEmotion Inference & Aggression Risk Scoring ===
hse_be = HSEmotionBackend(
    model_name=str(e_cfg.get("model_name", "enet_b2_8")),
    engine=str(e_cfg.get("engine", "onnx")),
    device="cpu",
    calibration_path=ROOT / e_cfg["calibration_path"] if e_cfg.get("calibration_path") else None,
)
face_samples = [sorted((ASSETS / "expression_samples").glob(f"{e}_*.jpg"))[0] for e in emos]

fig, axes = plt.subplots(2, 6, figsize=(16, 5.8), gridspec_kw={"height_ratios": [1.2, 1.0]})
for idx, fp in enumerate(face_samples):
    bgr = cv2.imread(str(fp))
    probs = hse_be.predict_proba(bgr)
    pred_emo = max(probs.items(), key=lambda kv: kv[1])[0]
    agg, distress = hse_be.compute_risk_scores(probs)

    axes[0, idx].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    axes[0, idx].set_title(f"True: {emos[idx]}\\nPred: {pred_emo}\\nAgg:{agg:.2f} | Fear:{distress:.2f}", fontsize=8.5)
    axes[0, idx].axis("off")

    vals = [probs.get(e, 0.0) for e in emos]
    bar_cols = ["#dc2626" if e == pred_emo else "#64748b" for e in emos]
    axes[1, idx].barh(emos, vals, color=bar_cols)
    axes[1, idx].set_xlim(0, 1.0)
    axes[1, idx].tick_params(axis="both", labelsize=7.5)
    if idx > 0:
        axes[1, idx].set_yticklabels([])

fig.suptitle("Live HSEmotion (enet_b2_8 + Real-Data Probe) Predictions & Aggression/Distress Scores", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
## Section 4 — Module 3: Body Movement, Violence & Following (Paper 2: Kumaran & Reddy, 2021)

1. **GMM (`MOG2`) Foreground Extraction:** Segments active motion regions from static background.
2. **Weighted Lucas–Kanade Optical Flow:** Estimates velocity fields $(U, V)$ over consecutive frames.
3. **Multi-ROI Covariance Descriptor (`MCOV F2`, $8\\times 8$ $\\to$ 36 dims):** Global + `3×4` spatial grid scored via L1-regularized `SGDClassifier` (`mcov_anomaly_threshold` loaded dynamically from config).
4. **Pose Violence & Following Kinematics:** Strikes, falls (`AR >= 1.30`), grapples, and sustained pairwise trailing across BoT-SORT tracks.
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
# === CELL 10: Graph 9 — Paper 2 Held-Out Evaluation (SCFD Real CCTV Windows) ===
mcov_thresh = float(m_cfg["mcov_anomaly_threshold"])
fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

rc = move_eval["roc_curve"]
axes[0, 0].plot(rc["fpr"], rc["tpr"], lw=2.5, color="#2563eb", label=f"MCOV-F2 + SGD-LR (AUC={move_eval['roc_auc']:.4f})")
axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0, 0].set_title("ROC Curve (Normal vs. Violent/Abnormal Windows)")
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].legend(loc="lower right")

pc = move_eval["pr_curve"]
axes[0, 1].plot(pc["recall"], pc["precision"], lw=2.5, color="#16a34a")
axes[0, 1].set_title("Precision-Recall Curve (Abnormal Class)")
axes[0, 1].set_xlabel("Recall")
axes[0, 1].set_ylabel("Precision")
axes[0, 1].set_xlim(0, 1)
axes[0, 1].set_ylim(0, 1.05)

cm_m = np.array(move_eval["confusion_matrix"], dtype=float)
cm_m_norm = cm_m / np.maximum(cm_m.sum(axis=1, keepdims=True), 1.0)
sns.heatmap(cm_m_norm, annot=True, fmt=".2f", cmap="Purples", xticklabels=["Normal", "Abnormal"], yticklabels=["Normal", "Abnormal"], ax=axes[1, 0])
axes[1, 0].set_title(f"Confusion Matrix (Acc={move_eval['accuracy']*100:.2f}% @ 0.50)")
axes[1, 0].set_xlabel("Predicted")
axes[1, 0].set_ylabel("True")

tsw = move_eval["threshold_sweep"]
axes[1, 1].plot(tsw["thresholds"], tsw["accuracy"], "o-", lw=2, label="Accuracy")
axes[1, 1].plot(tsw["thresholds"], tsw["f1"], "s-", lw=2, label="F1-Score")
axes[1, 1].axvline(mcov_thresh, color="#ef4444", ls="--", label=f"Low-FN Alert Threshold ({mcov_thresh:.2f})")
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
plt.axhline(mcov_thresh, color="#f59e0b", ls="--", label=f"MCOV Alert Threshold ({mcov_thresh:.2f})")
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
## Section 5 — Module 4: Full Integrated Surveillance Run (`BoT-SORT Re-ID` + Low-FN Fusion)

Here we execute the full `SurveillancePipeline` (`YOLOv8n-Pose` + **BoT-SORT Re-ID** + Weapon + Expression + Movement + `ThreatFusionEngine`) on real CCTV footage (`real_abnormal_cctv.mp4` vs `real_normal_cctv.mp4` or `CUSTOM_VIDEO_PATH`) and verify standalone module isolation:
- **Graph 11:** Synchronized Multi-Modal Threat Timeline using calibrated thresholds (`MEDIUM=0.32`, `HIGH=0.58`, `CRITICAL=0.78`).
- **Graph 12:** Annotated Keyframes showing BoT-SORT IDs, 17-point skeletons, weapon states, and Threat HUD, plus Normal vs. Abnormal clip comparison and single-module toggle verification.
"""
        ),
        code(
            """
# === CELL 12: Live End-to-End Pipeline Execution on Real Abnormal & Normal CCTV Clips ===
abn_default = ROOT / "samples" / "real_abnormal_cctv.mp4"
if not abn_default.exists():
    abn_default = sorted((ASSETS / "movement_samples").glob("abn_*.mp4"))[0]
target_video = Path(CUSTOM_VIDEO_PATH) if CUSTOM_VIDEO_PATH else abn_default

norm_video = ROOT / "samples" / "real_normal_cctv.mp4"
if not norm_video.exists():
    norm_video = sorted((ASSETS / "movement_samples").glob("norm_*.mp4"))[0]

print(f"Running full integrated pipeline (BoT-SORT Re-ID) on Abnormal: {target_video}")
os.chdir(ROOT)
pipeline = SurveillancePipeline(cfg)

def _run_clip(clip: Path, save_mp4: Path | None = None):
    pipeline.reset()
    writer = None
    rows, kf, incs = [], [], []
    expr_backends = {}
    with VideoSource(str(clip), target_fps=15.0, max_width=1280) as vs:
        for fidx, ts, frame in vs.frames():
            res, ann = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)
            for ex in res.expressions:
                expr_backends[ex.backend_used] = expr_backends.get(ex.backend_used, 0) + 1
            if save_mp4 is not None:
                if writer is None:
                    h, w = ann.shape[:2]
                    save_mp4.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(save_mp4), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, vs.effective_fps), (w, h))
                writer.write(ann)
            rows.append(
                {
                    "frame": fidx,
                    "time_s": ts,
                    "threat_score": res.threat_score,
                    "threat_level": res.threat_level.value,
                    "mcov_score": res.movement.mcov_global_score,
                    "pose_violence": max(res.movement.person_violence_scores.values(), default=0.0),
                    "aggression": max((e.aggression_score for e in res.expressions if e.quality_ok), default=0.0),
                    "weapons_n": len(res.weapons),
                    "following_n": len(res.movement.following_events),
                    "persons_n": res.persons_count,
                    "reasons": " | ".join(res.active_reasons),
                }
            )
            if res.incident is not None:
                incs.append(res.incident.to_dict())
                kf.append((fidx, ts, res.threat_level.value, res.threat_score, ann.copy()))
            elif fidx in (4, 12, 20, 26) and len(kf) < 6:
                kf.append((fidx, ts, res.threat_level.value, res.threat_score, ann.copy()))
    if writer is not None:
        writer.release()
    return pd.DataFrame(rows), kf, incs, expr_backends

out_mp4 = ROOT / "outputs" / "notebook_demo_annotated.mp4"
df_tl, keyframes, incidents, abn_backends = _run_clip(target_video, save_mp4=out_mp4)
df_norm_tl, _, norm_incs, norm_backends = _run_clip(norm_video, save_mp4=None)

print(f"Abnormal Clip : {len(df_tl)} frames | Mean={df_tl['threat_score'].mean():.3f} | Top5={df_tl['threat_score'].nlargest(5).mean():.3f} | Peak={df_tl['threat_score'].max():.3f} | Incidents={len(incidents)} | Expr Backends={abn_backends}")
print(f"Normal Clip   : {len(df_norm_tl)} frames | Mean={df_norm_tl['threat_score'].mean():.3f} | Top5={df_norm_tl['threat_score'].nlargest(5).mean():.3f} | Peak={df_norm_tl['threat_score'].max():.3f} | Incidents={len(norm_incs)} | Expr Backends={norm_backends}")

# Demonstrate Standalone Module Toggle (Movement-only mode)
pipeline.set_module_enabled("weapon", False)
pipeline.set_module_enabled("expression", False)
pipeline.set_module_enabled("movement", True)
df_mod_only, _, _, _ = _run_clip(target_video)
pipeline.set_module_enabled("weapon", True)
pipeline.set_module_enabled("expression", True)
print(f"Standalone Movement-Only Toggle -> Peak={df_mod_only['threat_score'].max():.3f} | Weapon hits={int(df_mod_only['weapons_n'].sum())}")
"""
        ),
        code(
            """
# === CELL 13: Graph 11 — Synchronized Multi-Modal Threat Fusion Timeline ===
t_med = float(fusion_th["medium"])
t_high = float(fusion_th["high"])
t_crit = float(fusion_th["critical"])

fig, ax = plt.subplots(figsize=(14, 4.8))
ax.axhspan(t_crit, 1.05, color="#ef4444", alpha=0.10, label=f"CRITICAL Zone (>={t_crit:.2f})")
ax.axhspan(t_high, t_crit, color="#f97316", alpha=0.10, label=f"HIGH Zone (>={t_high:.2f})")
ax.axhspan(t_med, t_high, color="#f59e0b", alpha=0.10, label=f"MEDIUM Zone (>={t_med:.2f})")

ax.plot(df_tl["time_s"], df_tl["threat_score"], lw=2.8, color="#dc2626", label="Abnormal Clip Fused Threat")
ax.plot(df_norm_tl["time_s"], df_norm_tl["threat_score"], lw=2.0, color="#16a34a", alpha=0.85, label="Normal Clip Fused Threat")
ax.plot(df_tl["time_s"], df_tl["mcov_score"], lw=1.6, color="#2563eb", ls="--", label="Paper 2 MCOV Score")
ax.plot(df_tl["time_s"], df_tl["pose_violence"], lw=1.6, color="#7c3aed", ls=":", label="Pose Violence Score")

w_hits = df_tl[df_tl["weapons_n"] > 0]
if not w_hits.empty:
    ax.scatter(w_hits["time_s"], w_hits["threat_score"], color="#991b1b", s=65, zorder=5, label="Weapon Detection Frame")

ax.set_title("End-to-End Multi-Modal Threat Fusion Timeline (BoT-SORT Re-ID + Low-FN Thresholds)")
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
    plt.suptitle("Annotated Surveillance Keyframes (BoT-SORT + Pose + Weapon + Threat HUD)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.show()

if incidents:
    display(pd.DataFrame(incidents)[["event_id", "timestamp_sec", "frame_idx", "threat_level", "score", "track_ids", "categories", "reasons"]])
else:
    display(df_tl[df_tl["threat_score"] >= t_med].head(10))
"""
        ),
        md(
            """
## Section 6 — Refreshed Combined 300-Clip SCFD Benchmark & Persistence Analysis

Aggregates the fresh video-by-video `SurveillancePipeline` run across **all 300 real SCFD CCTV clips** (`150` `noFight`, `150` `fight` from `seymanurakti/fight-detection-surv-dataset`; `outputs/combined_benchmark.json`) using **BoT-SORT Re-ID**, **HSEmotion (`enet_b2_8` + probe) + EMOTIC body/scene fallback**, and **persistence-gated `ThreatFusionEngine`**. Shows exact module routing coverage (`20,164` person-frames), Peak vs. Top-5 vs. Composite ROC curves, and multi-signal persistence operating points suppressing normal-clip false alarms.
"""
        ),
        code(
            """
# === CELL 15: Graph 13 — Refreshed 300-Clip SCFD Benchmark & ROC Curves ===
from sklearn.metrics import roc_auc_score, roc_curve

comb_path = ROOT / "outputs" / "combined_benchmark.json"
if not comb_path.exists():
    comb_path = ASSETS / "combined_benchmark.json"

comb = json.loads(comb_path.read_text())
csum = comb["summary"]
cclips = comb["clips"]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

# 13A: Confusion Matrix
cm_c = np.array(csum["confusion_matrix"], dtype=float)
sns.heatmap(
    cm_c,
    annot=True,
    fmt=".0f",
    cmap="Blues",
    xticklabels=["Pred Normal", "Pred Threat"],
    yticklabels=["True Normal", "True Threat"],
    ax=axes[0],
)
axes[0].set_title(
    f"300-Clip SCFD Matrix (@{csum['threshold']:.2f})\\n"
    f"Threat Recall={csum['recall_threat']*100:.2f}% | FN={int(cm_c[1,0])}"
)

# 13B: Peak vs Top-5 Persistent vs Multi-Signal Composite ROC
yt = np.array([c["label"] for c in cclips], dtype=np.int64)
ys_peak = np.array([c["peak_score"] for c in cclips], dtype=np.float64)
ys_top5 = np.array([c.get("top5_mean_score", c["peak_score"]) for c in cclips], dtype=np.float64)
ys_mcov = np.array([c.get("mcov_peak", 0.0) for c in cclips], dtype=np.float64)
ys_viol = np.array([c.get("violence_frames", 0) for c in cclips], dtype=np.float64)
ys_comp = 0.30 * ys_top5 + 0.40 * ys_mcov + 0.30 * np.clip(ys_viol / 8.0, 0.0, 1.0)

fpr_p, tpr_p, _ = roc_curve(yt, ys_peak)
fpr_5, tpr_5, _ = roc_curve(yt, ys_top5)
fpr_c, tpr_c, _ = roc_curve(yt, ys_comp)
axes[1].plot(fpr_p, tpr_p, lw=1.8, label=f"Peak Frame (AUC={csum['roc_auc']:.4f})")
axes[1].plot(fpr_5, tpr_5, lw=2.0, label=f"Top-5 Mean (AUC={roc_auc_score(yt, ys_top5):.4f})")
axes[1].plot(fpr_c, tpr_c, lw=2.6, color="#16a34a", label=f"Composite (AUC={roc_auc_score(yt, ys_comp):.4f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1].scatter([csum["eer"]], [csum["rd_at_eer"]], color="red", zorder=5, label=f"Peak EER={csum['eer']*100:.2f}%")
axes[1].set_title("Combined Pipeline ROC Curves (300 SCFD Clips)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right", fontsize=8)

# 13C: Per-Module Clip Trigger Rates
tn_r = csum["trigger_rates_normal"]
tt_r = csum["trigger_rates_threat"]
rkeys = ["weapon_any_rate", "mcov_high_rate", "pose_violence_rate", "expression_agg_rate", "following_rate"]
rlabels = ["Weapon", "MCOV", "Pose Viol.", "Expr Agg.\\n(@0.42)", "Following"]
rx = np.arange(len(rkeys))
axes[2].bar(rx - 0.18, [tn_r[k] * 100 for k in rkeys], 0.35, label="Normal Clips", color="#60a5fa")
axes[2].bar(rx + 0.18, [tt_r[k] * 100 for k in rkeys], 0.35, label="Threat Clips", color="#ef4444")
axes[2].set_xticks(rx)
axes[2].set_xticklabels(rlabels, rotation=15, ha="right")
axes[2].set_ylabel("Clips Triggered (%)")
axes[2].set_ylim(0, 112)
axes[2].set_title("Module Trigger Breakdown (Normal vs. Threat)")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
# === CELL 16: Graph 14 — Module 2 Fallback Routing & Multi-Signal Persistence Operating Points ===
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))

# 14A: 300-Clip Module 2 Backend Routing Coverage
b_cnt = csum.get("expr_backend_counts", {})
if b_cnt:
    b_labels = list(b_cnt.keys())
    b_vals = [b_cnt[k] for k in b_labels]
    total_pf = sum(b_vals)
    b_cols = ["#2563eb" if k == "hsemotion" else "#7c3aed" for k in b_labels]
    bars = axes[0].bar(b_labels, b_vals, color=b_cols, width=0.55)
    for bar, v in zip(bars, b_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + total_pf * 0.015, f"{v:,}\\n({v/total_pf*100:.1f}%)", ha="center", fontweight="bold", fontsize=9.5)
    axes[0].set_ylim(0, max(b_vals) * 1.22)
    axes[0].set_ylabel("Person-Frames Scored")
    axes[0].set_title(f"Module 2 Affect Routing Across 300 SCFD Clips\\n(Total = {total_pf:,} person-frames, 0 blind drops)")
else:
    axes[0].text(0.5, 0.5, "No expr_backend_counts in JSON", ha="center", va="center")

# 14B: Multi-Signal Persistence Operating Points (Recall vs FAR vs F1)
pop = csum.get("persistence_operating_points", {})
op_rows = [
    ("peak >= 0.32", csum["accuracy"], csum["precision_threat"], csum["recall_threat"], csum["f1_threat"], csum["false_alarm_rate"]),
]
for k, short in [
    ("recall_priority_mcov075_or_viol4", "mcov>=0.75\\n| viol>=4"),
    ("high_recall_top5_085_and_mcov065", "top5>=0.85\\n& mcov>=0.65"),
    ("balanced_mcov060_and_viol1", "mcov>=0.60\\n& viol>=1"),
    ("precision_balanced_mcov070_and_viol2", "mcov>=0.70\\n& viol>=2"),
]:
    if k in pop:
        m = pop[k]
        op_rows.append((short, m["accuracy"], m["precision_threat"], m["recall_threat"], m["f1_threat"], m["false_alarm_rate"]))

x_op = np.arange(len(op_rows))
w_op = 0.25
axes[1].bar(x_op - w_op, [r[3] * 100 for r in op_rows], w_op, label="Threat Recall (%)", color="#16a34a")
axes[1].bar(x_op, [r[4] * 100 for r in op_rows], w_op, label="Threat F1 (%)", color="#2563eb")
axes[1].bar(x_op + w_op, [r[5] * 100 for r in op_rows], w_op, label="False Alarm Rate (%)", color="#ef4444")
axes[1].set_xticks(x_op)
axes[1].set_xticklabels([r[0] for r in op_rows], fontsize=8)
axes[1].set_ylim(0, 112)
axes[1].set_ylabel("Percentage (%)")
axes[1].set_title("Persistence Rules: Recall vs. F1 vs. FAR (300 SCFD Clips)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()

# Master Summary Table across all modules (standalone + combined)
emotic_path = ASSETS / "emotic_eval.json"
em_row = {}
if emotic_path.exists():
    em_eval = json.loads(emotic_path.read_text())
    tm = em_eval["test_metrics"]
    em_row = {
        "Module / Benchmark": "Module 2B: EMOTIC Context Fallback (5,368 test persons)",
        "Primary Metric": f"mAP-26 = {tm['mean_ap_26']*100:.2f}%",
        "Secondary Metric": f"Agg AUC={tm['surveillance_groups']['aggression_roc_auc']:.4f} | VAD MAE={tm['vad_mae']['mean']:.4f}",
    }

rows_summary = [
    {"Module / Benchmark": "Module 1: Weapon (YOLOv8m, Zenodo 2,544 imgs)", "Primary Metric": f"mAP@50 = {weapon_eval['overall']['map50']*100:.2f}%", "Secondary Metric": f"P={weapon_eval['overall']['precision']*100:.2f}% / R={weapon_eval['overall']['recall']*100:.2f}%"},
    {"Module / Benchmark": "Module 2A: HSEmotion B2 + Probe (CK+ + RAF-DB 1,629)", "Primary Metric": f"Accuracy = {expr_eval['accuracy']*100:.2f}%", "Secondary Metric": f"Macro F1={expr_eval['classification_report']['macro avg']['f1-score']*100:.2f}% (vs NLPCA-SVM: 69.74%)"},
]
if em_row:
    rows_summary.append(em_row)
rows_summary.extend([
    {"Module / Benchmark": "Module 3: Movement (MCOV-F2 LR, SCFD 2,491 windows)", "Primary Metric": f"ROC-AUC = {move_eval['roc_auc']*100:.2f}%", "Secondary Metric": f"Acc={move_eval['accuracy']*100:.2f}% (vs Paper 2 UCSD AUC: 67.8%)"},
    {"Module / Benchmark": f"Module 4: Combined Fusion (300 SCFD Clips @ {csum['threshold']:.2f})", "Primary Metric": f"Recall={csum['recall_threat']*100:.2f}% (FN={int(cm_c[1,0])})", "Secondary Metric": f"Peak AUC={csum['roc_auc']:.4f} | Top5={csum.get('top5_roc_auc', 0):.4f} | Comp={csum.get('composite_roc_auc', 0):.4f}"},
])
display(pd.DataFrame(rows_summary))

display(pd.DataFrame([
    {"Rule": r[0].replace("\\n", " "), "Acc (%)": f"{r[1]*100:.2f}", "Prec (%)": f"{r[2]*100:.2f}", "Recall (%)": f"{r[3]*100:.2f}", "F1 (%)": f"{r[4]*100:.2f}", "FAR (%)": f"{r[5]*100:.2f}"}
    for r in op_rows
]))
"""
        ),
    ]

    nb["cells"] = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    print(f"Wrote notebook to {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parents[1] / "Akriti_Complete_Demonstration.ipynb")

# An Intelligent Threat Detection Framework for Smart Surveillance

Modular Indian-context CCTV surveillance framework combining three independent, integrable detection modules with a multi-modal Threat Fusion Engine, FastAPI backend, and Web Dashboard.

> **Real-Data Policy:** No synthetic images, synthetic videos, or synthetic compositing augmentations (`mosaic`, `mixup`, `copy_paste`) are used in training, validation, or testing.

---

## Modules

1. **Module 1 — Indian-Context Weapon Detector (`src/modules/weapon/`)**
   - Classes: `gun`, `knife`, `blunt_object` (wooden stick / *lathi*, iron rod, bat/pipe) aligned with `arXiv:2606.05708`.
   - Distinguishes **`WEAPON_PRESENT`**, **`WEAPON_IN_USE`** (pose + wrist velocity + arm elevation per `arXiv:2010.13753` / `arXiv:2503.12215`), **`WEAPON_PARTIALLY_OCCLUDED`** (zoomed person/hand-torso ROI pass + overlap checks), **`TEMPORARILY_OCCLUDED`** (track-memory persistence), and **`SUSPECTED_CONCEALED_WEAPON`** (post-sighting concealment + gait arm-swing asymmetry & waistband reach cues).

2. **Module 2 — Facial Expression & Context Emotion Detector (`src/modules/expression/`)**
   - **Primary clear-face stream:** **HSEmotion / EmotiEffLib (Savchenko, 2021)** `enet_b2_8` ONNX backbone (pretrained on VGGFace2, fine-tuned on real AffectNet 8-class faces) with an L2-regularized real-data linear probe (`StandardScaler` + `LogisticRegression` trained strictly on real `CK+` + `RAF-DB` faces), replacing the prior **Reddy et al. (2019)** Haar/Gabor + NLPCA-SVM baseline (kept for reproducible ablation).
   - **CCTV fallback stream:** Dual-stream **EMOTIC (Kosti et al., 2020)** `ResNet-18` body + full-scene context network predicting 26 multi-label emotions and continuous Valence–Arousal–Dominance (VAD) whenever the face quality gate rejects a blurry, tiny, or turned-away crop.
   - Outputs rolling **Aggression** and **Distress** risk scores per tracked `track_id`.

3. **Module 3 — Body Movement, Violence & Following Detector (`src/modules/movement/`)**
   - Implements **Kumaran & Reddy (*IET Image Processing*, 2021)**: **GMM (`MOG2`)** foreground extraction → **Weighted Lucas–Kanade Optical Flow** → **Multi-ROI Covariance (`MCOV` $F_2$ $8\times8$)** → **L1-regularized SGD Logistic Regression** (with online `partial_fit`).
   - Adds person-level **Pose Violence Kinematics** (strikes, close-range grappling/lunges, sudden falls) and pairwise **Following / Stalking Trajectory Analysis** (trailing behind target, matched heading/speed, isolation multiplier).

4. **Module 4 — Threat Fusion, Evidence & Dashboard (`src/fusion/`, `src/app/`, `web/`)**
   - Fuses active module outputs into `NONE` / `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` with cooldown hysteresis, JPEG snapshots, MP4 pre-event clips, and SQLite/JSONL incident logs.

---

## Quick Start

### 1. Run Web Dashboard
```bash
.venv/bin/python -m uvicorn src.app.server:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` to upload CCTV videos, connect webcam/RTSP streams, toggle individual modules ON/OFF, and inspect logged incidents.

### 2. Run CLI (Standalone Module or Full Pipeline)
```bash
# Full integrated system
.venv/bin/python cli.py --source /path/to/cctv.mp4 --mode full --out-video outputs/annotated.mp4

# Run individual modules standalone
.venv/bin/python cli.py --source /path/to/cctv.mp4 --mode weapon
.venv/bin/python cli.py --source /path/to/cctv.mp4 --mode expression
.venv/bin/python cli.py --source /path/to/cctv.mp4 --mode movement
```

### 3. Train on Real Datasets
```bash
# 1. Prepare real Indian weapon dataset (Hugging Face real images + local real lathi/rod YOLO dir)
.venv/bin/python -m training.datasets.prepare_indian_weapon_dataset --download-hf --local-blunt-dir /path/to/real_lathi_rod
.venv/bin/python -m training.train_weapon_yolo --data data/weapons_indian/data.yaml

# 2. Evaluate HSEmotion and train real-data linear probe on CK+ + RAF-DB
.venv/bin/python -m training.train_eval_hsemotion --data-dir data/expressions_real --rafdb-full-dir data/rafdb_full

# 2b. Train EMOTIC dual-stream body + scene context fallback on real EMOTIC CVPR17 images
.venv/bin/python -m training.train_emotic_context --data-dir data/emotic_real --epochs 8

# 3. Train Paper 2 Movement MCOV-LR model on real CCTV videos (e.g. UMN, UCSD, SCVD, RWF-2000)
.venv/bin/python -m training.datasets.prepare_movement_dataset --normal-src /path/to/normal --abnormal-src /path/to/abnormal
.venv/bin/python -m training.train_movement_mcov --data-dir data/movement_real
```

### 4. Run Deterministic Tests
```bash
.venv/bin/pytest -v
```

# Datasets, Training Protocol, and System Implementation

A foundational design requirement of this project is strict adherence to authentic real-world data across all training, validation, and testing stages. Generative imagery, synthetic video renders, and pixel-compositing augmentations are completely excluded so that reported performance reflects genuine camera physics, real lighting contrast, and natural human pose mechanics.

## Real-World Dataset Curation

@tbl-datasets summarizes the curated datasets spanning all three analytical modules and combined system evaluation.

| Module | Data Sources | Taxonomy / Labels | Sample Volume | Policy Constraints |
| :--- | :--- | :--- | :--- | :--- |
| Weapon Detector (`Module 1`) | Zenodo Dangerous Items, HF WeaponDetection\_Grouped, real *lathi*/rod YOLO data | `gun`, `knife`, `blunt_object` | 2,544 held-out images (2,627 instances) | Real images only; mosaic, mixup, and copy-paste set to 0.0 |
| Facial Expression (`Module 2a`) | CK+ (927 images) and RAF-DB (4,500 images); full RAF-DB (15,339) | `anger`, `disgust`, `fear`, `joy`, `sad`, `surprise` | 5,427 faces (3,798 train / 1,629 test) | Pretrained HSEmotion + real-data linear probe; zero synthetic data |
| Context Fallback (`Module 2b`) | EMOTIC CVPR 2017 real images (`emodb_small`, `ade20k`, `mscoco`) | 26 discrete emotions + continuous VAD (1--10) | 16,001 train / 2,397 val / 5,369 test persons | Real body crops + full-frame scenes; triggered when face gate fails |
| Movement & Violence (`Module 3`) | SCFD / SCVD real CCTV surveillance clips | `normal` vs `abnormal` | 300 clips (150 normal / 150 abnormal); 2,491 test windows | Max 180 frames/clip at 15 FPS and 480 px width for training |
| End-to-End Integration (`Module 4`) | SCVD balanced real CCTV evaluation split | `normal` vs `threat` | 300 real clips (150 normal / 150 threat) | Evaluated at `threshold = 0.32` without synthetic clips |

: Summary of real-world training and held-out benchmark datasets. {#tbl-datasets}

### Indian-Context Weapon Dataset Preparation

`training/datasets/prepare_indian_weapon_dataset.py` consolidates multiple public real-image collections while normalizing label synonyms (`pistol`, `handgun`, `rifle` $\to$ `gun`; `blade`, `machete`, `dagger` $\to$ `knife`; `stick`, `lathi`, `iron_rod`, `baseball_bat` $\to$ `blunt_object`) into three target classes. Negative background frames with empty label files are preserved, so the detector encounters non-threatening hand-held objects such as mobile phones during training without fabricating cropped pastes.

### Real Facial Affect Corpus

`training/datasets/prepare_expression_dataset.py` merges controlled frontal expression sequences from CK+ [@lucey2010extended] (927 frames) with unconstrained wild surveillance-like faces from RAF-DB [@li2017reliable] (4,500 frames), totaling 5,427 labeled images across six classes: `anger` (1,126), `disgust` (392), `fear` (154), `joy` (2,100), `sad` (874), and `surprise` (781). Using a fixed random seed, `train_test_split` creates a stratified 70/30 split yielding 3,798 training faces and 1,629 held-out evaluation faces.

### Real Surveillance Motion Benchmarks

`training/datasets/prepare_movement_dataset.py` organizes real surveillance camera videos into binary `normal` and `abnormal` pools drawn from benchmarks including SCVD [@aremu2024ssivd] and the RWF-2000 violence database [@cheng2021rwf] (150 normal and 150 abnormal clips in the evaluated SCFD benchmark). For `MCOV` regression training (`training/train_movement_mcov.py`), up to 180 frames per video are sampled at 15 FPS and 480 px width, producing 4-frame window descriptors split 70/30 with stratification across 2,491 evaluation windows.

## Model Training Configuration

1. **Weapon YOLOv8m Training (`training/train_weapon_yolo.py`):** Initialized from `yolov8m.pt` and fine-tuned on the clean consolidated object detection split (8,431 training and 4,567 validation real images) [@varghese2024yolov8] for 60 epochs across dual Tesla V100 GPUs at image resolution 640 px and batch size 32 (`3086.39` s total wall time). Crucially, `mosaic=0.0`, `mixup=0.0`, and `copy_paste=0.0` disable all synthetic image-blending augmentations. Final weights are persisted to `weights/weapon_indian_yolov8.pt`.
2. **Module 2 HSEmotion Calibration Probe (`training/train_eval_hsemotion.py`):** Evaluates zero-shot ONNX `enet_b0_8_best_vgaf` and `enet_b2_8` backbones [@savchenko2021facial] on the exact 1,629 held-out CK+ plus RAF-DB test images, extracts frozen 1,408-dimensional `enet_b2_8` embeddings over the 3,798 real training faces, and fits an L2-regularized multinomial `LogisticRegression` probe (`weights/expression_hsemotion_probe.joblib`) with class-weighting and regularization tuned strictly without synthetic data.
3. **Module 2 EMOTIC Context Fallback Training (`training/train_emotic_context.py`):** Trains the dual-stream ResNet-18 `EmoticDualStreamNet` [@kosti2019context] on an NVIDIA RTX A2000 (12 GB) GPU for 8 epochs using mixed-precision AMP, batch size 48, `AdamW` ($\text{lr}=3\times10^{-4}$, weight decay $10^{-4}$), `CosineAnnealingLR`, damped class-balanced `BCEWithLogitsLoss`, and `0.5 * SmoothL1Loss` on normalized VAD targets. Checkpoints are saved to `weights/expression_emotic_context.pt`.
4. **Paper 2 MCOV-LR Training (`training/train_movement_mcov.py`):** Computes standardized 36-dimensional $F_2$ upper-triangular covariance vectors across real CCTV videos and optimizes L1-regularized Logistic Regression (`SGDClassifier`, `alpha=1e-4`, 1,000 max iterations) saved to `weights/movement_mcov_lr.joblib`.

## Deployment Interfaces and Evidence Persistence

Beyond training scripts, the framework ships as a full-stack smart surveillance application controlled by `configs/default.yaml`:

- **FastAPI Web Server (`src/app/server.py`):** Provides a Representational State Transfer (REST) Application Programming Interface (API) exposing health diagnostics (`/api/health`), dynamic module toggles (`/api/modules/toggle`), uploaded video analysis returning annotated MP4 URLs and timelines (`/api/analyze/upload`), incident query endpoints (`/api/incidents`), and real-time webcam or RTSP frame streaming over WebSockets (`/ws/stream`).
- **Interactive Web Dashboard (`web/index.html`, `web/app.js`):** Allows operators to toggle individual Weapon, Expression, and Movement modules live, inspect bounding boxes with Heads-Up Display (HUD) telemetry, and browse captured evidence clips.
- **Command-Line Runner (`cli.py`) & Benchmark Harness (`training/evaluate_combined.py`):** Supports headless execution (`--mode full|weapon|expression|movement`) as well as sharded clip benchmarking exported to JSON.
- **Evidence Store (`src/fusion/evidence.py`):** Whenever `ThreatLevel >= MEDIUM` clears the 8.0 s alert cooldown, writes an annotated JPEG snapshot, dumps the 45-frame (3.0 s) rolling MP4 video buffer, appends an audit record to `incidents.jsonl`, and inserts a queryable row keyed by Universally Unique Identifier (UUID) into SQLite (`incidents.db`).

## Verification and Unit Test Suite

Correctness of geometric contracts, mathematical dimensions, tracking logic, and REST endpoints is verified by 15 deterministic unit tests (`tests/`) executed with `pytest`, all passing in 3.87 s:

- `test_api.py`: Verifies FastAPI health telemetry and independent module enable/disable toggles.
- `test_core.py`: Checks YAML configuration merging, bounding-box IoU and expansion math, and skeleton Keypoint confidence filtering.
- `test_paper_features.py`: Validates exact feature vector dimensions (`LA` 256 dims, Gabor 1,280 dims, Lucas–Kanade velocity maps, `MCOV` covariance dimensions 10, 36, and 105 for $F_1$, $F_2$, and $F_3$), HSEmotion and EMOTIC aggression/distress risk mapping, and automatic clear-face (`hsemotion`) versus quality-gated (`emotic_context`) fallback routing.
- `test_weapon_logic.py`: Tests Indian weapon alias normalization (`lathi`, `iron_rod`, `machete`), cross-pass NMS deduplication, wrist association, and concealed-carry asymmetric gait detection versus symmetric normal walking.
- `test_movement_and_fusion.py`: Tests multi-second following detection, sudden posture-collapse fall alerts, `WEAPON_IN_USE` CRITICAL escalation, cooldown suppression, and multi-modal escalation rules.

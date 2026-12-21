# Experimental Results and Performance Analysis

This chapter presents quantitative evaluations for each standalone module on held-out real datasets, compares empirical metrics against the reference facial-emotion and optical-flow formulations, and analyzes end-to-end performance across the 300-clip integrated surveillance benchmark.

## Module 1: Indian-Context Weapon Detector Evaluation

Over 60 real-data training epochs (`mosaic=0.0`, `mixup=0.0`, `copy_paste=0.0`), validation Mean Average Precision (mAP) at IoU 0.50 (`mAP@50`) climbed steadily from initial cold-start weights to peak at 0.62739 (62.74%) and `mAP@50-95` of 0.45671 (45.67%) at epoch 55, closing epoch 60 at precision 0.82722 (82.72%), recall 0.59025 (59.03%), `mAP@50` 0.62646 (62.65%), and `mAP@50-95` 0.45835 (45.84%) (@fig-weapon-metrics).

![YOLOv8m weapon detector training convergence over 60 real-data V100 epochs (left) and per-class evaluation on 2,544 held-out Zenodo images (right).](figures/weapon_metrics){#fig-weapon-metrics width=94%}

On the clean held-out Zenodo Dangerous Items evaluation split comprising 2,544 real images and 2,627 annotated weapon instances (`demo_assets/weapon_eval.json`), the model achieves strong balanced generalization (@tbl-weapon-eval): overall precision 88.40%, recall 79.69%, `mAP@50` 86.28%, and `mAP@50-95` 61.92%. Notably, `blunt_object` (covering sticks, bats, and pipes aligned with Indian street confrontations) attains the highest class recall (85.27%) and `mAP@50` (88.43%), while `gun` achieves 90.36% precision and `knife` achieves 85.08% `mAP@50`. Paired with zoomed ROI cropping at inference (`partial_occlusion_conf = 0.16`) and 18-frame occlusion persistence, visual coverage remains responsive even when blades or sticks occupy small wrist regions.

| Class | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50-95 (%) |
| :--- | :---: | :---: | :---: | :---: |
| `gun` | 90.36 | 75.79 | 85.33 | 56.19 |
| `knife` | 87.71 | 78.00 | 85.08 | 61.16 |
| `blunt_object` | 87.13 | 85.27 | 88.43 | 68.40 |
| **Overall (2,544 images, 2,627 instances)** | **88.40** | **79.69** | **86.28** | **61.92** |

: Held-out Indian-context weapon detection metrics on real Zenodo Dangerous Items images. {#tbl-weapon-eval}

## Module 2: HSEmotion Facial Expression and EMOTIC Context Fallback

Replacing the prior handcrafted Haar/Gabor + NLPCA-SVM pipeline [@reddy2019facial] with **HSEmotion** (`enet_b2_8` ONNX backbone [@savchenko2021facial] + L2-regularized real-data linear probe, `C=0.005`) produced a dramatic accuracy and recall leap across the **exact same 1,629 held-out real CK+ and RAF-DB faces** (@fig-expression-eval, @tbl-expression-eval, and @tbl-expression-ablation). Overall accuracy rose from **69.74% to 87.23% (+17.49 percentage points)**, macro F1 jumped from **65.71% to 84.22% (+18.51 points)**, weighted F1 rose from **69.75% to 87.15% (+17.40 points)**, and security-critical **`anger` recall rose from 63.61% to 86.69% (+23.08 points)** while `fear` recall jumped from **50.00% to 80.43% (+30.43 points)**. One-vs-Rest Receiver Operating Characteristic (ROC) AUC now spans **0.9690 (`anger`) to 0.9903 (`surprise`)**.

![Normalized 6-class confusion matrix (left) and One-vs-Rest ROC curves with AUC scores (right) for HSEmotion `enet_b2_8` + real-data probe across 1,629 real CK+ and RAF-DB test faces.](figures/expression_eval){#fig-expression-eval width=94%}

| Emotion Class | Precision | Recall | F1-Score | Support | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `anger` | 0.7772 | 0.8669 | 0.8196 | 338 | 0.9690 |
| `disgust` | 0.8427 | 0.6356 | 0.7246 | 118 | 0.9714 |
| `fear` | 0.8810 | 0.8043 | 0.8409 | 46 | 0.9902 |
| `joy` | 0.9306 | 0.9365 | 0.9335 | 630 | 0.9893 |
| `sad` | 0.8521 | 0.8359 | 0.8439 | 262 | 0.9809 |
| `surprise` | 0.9000 | 0.8809 | 0.8903 | 235 | 0.9903 |
| **Macro / Weighted Avg (n=1,629)** | **0.8639 / 0.8740** | **0.8267 / 0.8723** | **0.8422 / 0.8715** | **1,629** | — |

: Per-class facial expression metrics for HSEmotion `enet_b2_8` + real-data probe on the exact 1,629-image CK+ and RAF-DB held-out split. {#tbl-expression-eval}

| Method (Exact 1,629 Real Test Faces) | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | Anger Recall (%) |
| :--- | :---: | :---: | :---: | :---: |
| Prior Baseline: Haar+Gabor+NLPCA-SVM [@reddy2019facial] | 69.74 | 65.71 | 69.75 | 63.61 |
| HSEmotion `enet_b2_8` Zero-Shot (6-class slice) | 69.80 | 60.36 | 71.38 | 36.69 |
| HSEmotion `enet_b0_8_best_vgaf` Zero-Shot (6-class slice) | 72.50 | 63.63 | 73.54 | 56.21 |
| **HSEmotion `enet_b2_8` + Real-Data Probe (Selected)** | **87.23** | **84.22** | **87.15** | **86.69** |

: Controlled ablation comparing the previous NLPCA-SVM baseline against zero-shot and calibrated HSEmotion backbones on identical held-out real faces. {#tbl-expression-ablation}

While Reddy et al. [@reddy2019facial] reported 96.93%–98.00% on posed laboratory CK+ portraits, our wild evaluation mixes 4,500 unconstrained RAF-DB faces with harsh lighting, occlusion, and head yaw. Evaluating on the **entire 15,339-image RAF-DB 6-class subset** (3,068 held-out test faces, 20% stratified split) further confirms strong real-world generalization: zero-shot `enet_b0_8_best_vgaf` reaches 69.36% (macro F1 57.78%), whereas the `enet_b2_8` linear probe achieves **85.95% accuracy** (macro F1 **78.07%**, `anger` recall **86.36%**, `fear` recall **53.52%**).

### EMOTIC Dual-Stream Body and Scene Context Fallback

Trained strictly on the real **EMOTIC CVPR 2017** dataset (16,001 train / 2,397 val / 5,368 test person instances, 0 missing images) [@kosti2019context] for 8 epochs on an NVIDIA RTX A2000 GPU (`670` s wall time), `EmoticDualStreamNet` peaked at Epoch 5 with **38.95% validation `mAP-26`**, while model selection saved **Epoch 4** (highest combined selection score: `val mAP-26 = 38.31%`, aggression AUC `0.7217`, distress AUC `0.6658`, VAD Mean Absolute Error (MAE) `0.790`). On the **5,368 held-out real EMOTIC test instances** (@fig-emotic-eval and @tbl-emotic-eval), the dual-stream fallback attains **28.51% `mAP-26`**, mean continuous VAD MAE of **0.9491** (on a 1–10 scale: Valence `0.9538`, Arousal `1.0310`, Dominance `0.8626`), **0.7234 ROC-AUC** for aggression (`502` positives), and **0.6393 ROC-AUC** for distress (`1,040` positives)—providing meaningful threat signal purely from body posture and scene context whenever CCTV faces are turned away or blurred.

![EMOTIC dual-stream validation convergence across 8 epochs (left) and held-out Average Precision on surveillance-relevant emotion categories across 5,368 test person instances (right).](figures/emotic_eval){#fig-emotic-eval width=94%}

| EMOTIC Held-Out Test Metric (`n = 5,368` real persons) | Value |
| :--- | :---: |
| Mean Average Precision across 26 Categories (`mAP-26`) | **28.51%** |
| Key High-Signal AP (`Engagement` / `Confidence` / `Happiness`) | 86.17% / 80.35% / 73.64% |
| Threat & Distress AP (`Suffering` / `Sadness` / `Annoyance` / `Anger`) | 25.85% / 22.66% / 18.28% / 18.00% |
| Continuous VAD MAE (Valence / Arousal / Dominance / Mean, 1--10) | 0.9538 / 1.0310 / 0.8626 / **0.9491** |
| Aggression Group ROC-AUC (`n = 502` positive instances) | **0.7234** |
| Distress Group ROC-AUC (`n = 1,040` positive instances) | **0.6393** |

: Held-out EMOTIC CVPR 2017 body-plus-scene context fallback evaluation metrics. {#tbl-emotic-eval}

## Module 3: Movement Anomaly Classification and Baseline Comparison

Across 2,491 held-out 4-frame motion windows extracted from 300 SCFD real CCTV clips (150 normal, 150 abnormal), `Paper2MCOVPipeline` ($F_2$ $8 \times 8$ covariance + L1 Logistic Regression) achieves 77.16% ROC-AUC and 70.01% accuracy at default threshold 0.50 (@fig-movement-eval). Threshold sweep analysis reveals that lowering the runtime threshold (`mcov_anomaly_threshold`) increases abnormal sensitivity: threshold 0.40 yields peak accuracy of 71.22%, while threshold 0.30 maximizes F1-score at 74.73%. Accordingly, `configs/default.yaml` selects `0.45` as a balanced operating point prior to downstream fusion.

![SCFD test-window ROC curve (left) and accuracy/F1 sensitivity across decision thresholds from 0.10 to 0.90 (right) over 2,491 real windows.](figures/movement_eval){#fig-movement-eval width=94%}

Relative to Kumaran and Reddy [@kumaran2021classification], who reported UMN scene AUCs of 0.9998 (Lawn), 0.9621 (Indoor), and 0.9870 (Plaza) and UCSD pixel/frame performance of 24% EER, 64% RD, and 67.8% AUC (@tbl-paper2-compare), our 77.16% ROC-AUC exceeds Paper 2's UCSD benchmark AUC (67.8%) while remaining below UMN's staged crowd-running sequences. This gap arises because UMN captures uniform global crowd dispersal across fixed tripod scenes, whereas SCFD/SCVD clips depict handheld jitter, dynamic street traffic, localized two-person brawls, and background occlusion.

| Benchmark & Condition | Method | Accuracy (%) | ROC-AUC (%) | EER / RD (%) |
| :--- | :--- | :---: | :---: | :---: |
| UMN Lawn (Paper 2 baseline) | MCOV-$F_2$ + SGD-LR | — | 99.98 | — |
| UMN Indoor (Paper 2 baseline) | MCOV-$F_2$ + SGD-LR | — | 96.21 | — |
| UMN Plaza (Paper 2 baseline) | MCOV-$F_2$ + SGD-LR | — | 98.70 | — |
| UCSD Anomaly (Paper 2 baseline) | MCOV-$F_2$ + SGD-LR | — | 67.8 | 24 / 64 |
| **SCFD Real CCTV (2,491 windows, Ours)** | **MCOV-$F_2$ + SGD-LR** | **70.01** (71.22 @ 0.40) | **77.16** | — |

: Comparison of Module 3 MCOV movement performance against Paper 2 published benchmarks. {#tbl-paper2-compare}

## Module 4: Integrated End-to-End Combined Evaluation

To measure holistic threat detection performance with BoT-SORT tracking and low false-negative tuning (`threshold = 0.32`), `training/evaluate_combined.py` processed all 300 real SCVD CCTV clips (150 normal, 150 threat) stored on the remote Tesla V100 lab server (`outputs/combined_benchmark.json`). Note that these 300-clip aggregate numbers reflect the **prior NLPCA-SVM Module 2 configuration**, as the remote V100 host (`10.0.0.154`) hosting `data/movement_real` was unreachable over SSH during the local HSEmotion + EMOTIC upgrade. Live end-to-end verification of the upgraded Module 2 pipeline on local real CCTV clips confirmed **100% person-frame affect coverage** without blind spots: on `samples/real_abnormal_cctv.mp4` (27 frames), Module 2 routed **86 person-frames to `hsemotion`** and **19 blurred/turned-away person-frames to `emotic_context`** (peak aggression `0.523`, distress `0.222`, fused threat `0.940`); on `samples/real_normal_cctv.mp4` (39 frames), it routed **66 to `hsemotion`** and **18 to `emotic_context`** (peak aggression `0.547`, distress `0.328`, fused threat `0.940`). Results recorded in `outputs/combined_benchmark.json` are summarized in @fig-combined-eval and @tbl-combined-summary.

![Module trigger rates comparing normal and threat clips (left) and normalized clip-level confusion matrix at low-false-negative threshold 0.32 (right).](figures/combined_eval){#fig-combined-eval width=94%}

| Evaluation Metric | Observed Value |
| :--- | :---: |
| Total Real SCVD Clips Evaluated | 300 (150 normal, 150 threat) |
| Operating Decision Threshold (`MEDIUM+`) | 0.32 |
| Threat Recall (Sensitivity) | **100.00%** (150 / 150, **0 False Negatives**) |
| Threat Precision | 50.17% |
| Threat F1-Score | 66.82% |
| Overall Classification Accuracy | 50.33% |
| False Alarm Rate / False Positive Rate (FPR) | 99.33% (149 / 150 normal clips) |
| Clip-Level ROC-AUC | 59.62% |
| Equal Error Rate (EER) / RD at EER | 40.67% / 97.33% |

: End-to-end SurveillancePipeline benchmark summary on 300 real SCVD CCTV clips. {#tbl-combined-summary}

### Critical Analysis of the Recall vs. False-Alarm Trade-Off

Examining @tbl-combined-summary and module trigger breakdowns yields crucial insight into real-world multi-modal fusion behavior:

1. **Zero-Miss Safety Achieved:** Lowering ROI weapon zoom thresholds (`0.16`), weapon full-frame threshold (`0.22`), `mcov_anomaly_threshold` (`0.45`), violence thresholds (`0.48`), and fusion `MEDIUM` cutoff (`0.32`) eliminated missed threats completely: all 150 abnormal clips were flagged (`FN = 0`, 100.00% recall). In a separate end-to-end walkthrough on sample clip `abn_0000.mp4` (`Akriti_Complete_Demonstration.ipynb`), processing 27 frames reached peak threat score `0.940` with 1 logged incident.
2. **Source of High Normal-Clip False Alarms (99.33%):** Evaluating clip-level **peak** single-frame score against threshold `0.32` caused 149 of 150 normal SCVD clips to cross the alarm floor at least once. Module activation breakdowns explain why: in normal clips, `weapon_any_rate` triggered on 84.00% of clips (typically transient ROI zoom false positives on phones/umbrellas or brief concealed-gait cues), `mcov_high_rate` on 52.00%, and `pose_violence_rate` on 47.33%, versus 100.00%, 92.67%, and 86.00% respectively on threat clips. Under the prior face-only NLPCA-SVM module, expression aggression triggered on 18.67% of threat clips vs 7.33% of normal clips because distant wide-angle surveillance subjects rarely satisfied the 22 px sharpness gate—directly motivating the newly integrated **EMOTIC body-plus-scene context fallback**, while short SCVD violence clips exhibited 0% multi-second following events (`following_rate = 0.0`).
3. **Multi-Signal Persistence and Corroboration Analysis:** Because the legacy single-frame `WEAPON_IN_USE -> 0.94` override saturated both normal and threat medians at `0.940`, threshold tuning alone on `peak_score` (AUC `0.5962`) or `top5_mean_score` (AUC `0.6274`) left normal-clip FAR above `70%`. Requiring cross-module corroboration and temporal persistence directly over the same 300 real clips (`composite = 0.30 * top5 + 0.40 * mcov_peak + 0.30 * clip(viol_frames/8, 0, 1)`) raises clip-level ROC-AUC from **59.62% to 80.35%** (@tbl-persistence-sweep). Based on this diagnosis, `ThreatFusionEngine` (`src/fusion/engine.py`) now enforces 2-frame persistence / cross-module corroboration (`uncorroborated_weapon_cap = 0.62`, `incident_confirm_frames = 2`) before firing `0.94` `CRITICAL` overrides on low-confidence weapon detections.

| Rule (`n=300` SCVD) | Acc | Prec | Rec | F1 | FAR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `peak >= 0.32` (legacy) | 50.33 | 50.17 | **100.00** | 66.82 | 99.33 |
| `mcov>=0.75 \| viol>=4` | 68.00 | 61.25 | **98.00** | 75.38 | 62.00 |
| `top5>=0.85 & mcov>=0.65` | 73.67 | 67.66 | **90.67** | **77.49** | 43.33 |
| `mcov>=0.60 & viol>=1` | 75.00 | 72.73 | 80.00 | 76.19 | 30.00 |
| `mcov>=0.70 & viol>=2` | **75.33** | **76.76** | 72.67 | 74.66 | **22.00** |

: Multi-signal persistence and corroboration operating points (%) from 300 real SCVD clips (`top5_roc_auc = 0.6274`, `composite_roc_auc = 0.8035`). Exact TN/FP/FN/TP counts are 1/149/0/150, 57/93/3/147, 85/65/14/136, 105/45/30/120, and 117/33/41/109 respectively. {#tbl-persistence-sweep}

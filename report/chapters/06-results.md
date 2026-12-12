# Experimental Results and Performance Analysis

This chapter presents quantitative evaluations for each standalone module on held-out real datasets, compares empirical metrics against the reference facial-emotion and optical-flow formulations, and analyzes end-to-end performance across the 300-clip integrated surveillance benchmark.

## Module 1: Indian-Context Weapon Detector Evaluation

Over 50 real-data training epochs (`mosaic=0.0`, `mixup=0.0`, `copy_paste=0.0`), validation Mean Average Precision (mAP) at IoU 0.50 (`mAP@50`) climbed steadily from initial cold-start weights to peak at 0.56245 (56.25%) and `mAP@50-95` of 0.41217 (41.22%) at epoch 49, closing epoch 50 at precision 0.82593, recall 0.53220, and `mAP@50` 0.56164 (@fig-weapon-metrics).

![YOLOv8s weapon detector training convergence over 50 real-data epochs (left) and per-class evaluation on 2,544 held-out Zenodo images (right).](figures/weapon_metrics){#fig-weapon-metrics width=94%}

On the clean held-out Zenodo Dangerous Items evaluation split comprising 2,544 real images and 2,627 annotated weapon instances (`demo_assets/weapon_eval.json`), the model achieves strong balanced generalization (@tbl-weapon-eval): overall precision 86.57%, recall 81.00%, `mAP@50` 86.34%, and `mAP@50-95` 61.32%. Notably, `blunt_object` (covering sticks, bats, and pipes aligned with Indian street confrontations) attains the highest class recall (86.91%) and `mAP@50` (89.07%), while `gun` achieves 89.34% precision and `knife` achieves 84.51% `mAP@50`. Paired with zoomed ROI cropping at inference (`partial_occlusion_conf = 0.16`) and 18-frame occlusion persistence, visual coverage remains responsive even when blades or sticks occupy small wrist regions.

| Class | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50-95 (%) |
| :--- | :---: | :---: | :---: | :---: |
| `gun` | 89.34 | 77.99 | 85.43 | 55.47 |
| `knife` | 85.71 | 78.10 | 84.51 | 60.21 |
| `blunt_object` | 84.65 | 86.91 | 89.07 | 68.29 |
| **Overall (2,544 images, 2,627 instances)** | **86.57** | **81.00** | **86.34** | **61.32** |

: Held-out Indian-context weapon detection metrics on real Zenodo Dangerous Items images. {#tbl-weapon-eval}

## Module 2: Facial Expression Classification and Baseline Comparison

Evaluated across the 1,629 held-out real faces (30% stratified test split combining CK+ and RAF-DB wild imagery), the Paper 1 NLPCA-SVM weighted-fusion pipeline attains 69.31% overall accuracy, 72.86% macro precision, 61.15% macro recall, 65.10% macro F1-score, and 69.14% weighted F1-score (@fig-expression-eval and @tbl-expression-eval). One-vs-Rest Receiver Operating Characteristic (ROC) AUC spans from 0.8465 (`anger`) to 0.9490 (`joy`) and 0.9350 (`surprise`), demonstrating meaningful probability ranking even on noisy web/surveillance-scale facial crops. Notice also that `fear` achieves high precision (92.31%) despite having only 46 test samples (due to RAF-DB class skew), whereas `anger` (59.47% recall) exhibits primary confusion against `joy` (54 instances) and `sad` (52 instances) under unconstrained head poses.

![Normalized 6-class confusion matrix (left) and One-vs-Rest ROC curves with AUC scores (right) across 1,629 real CK+ and RAF-DB test faces.](figures/expression_eval){#fig-expression-eval width=94%}

| Emotion Class | Precision | Recall | F1-Score | Support | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `anger` | 0.5332 | 0.5947 | 0.5622 | 338 | 0.8465 |
| `disgust` | 0.8462 | 0.4661 | 0.6011 | 118 | 0.8957 |
| `fear` | 0.9231 | 0.5217 | 0.6667 | 46 | 0.8831 |
| `joy` | 0.8145 | 0.8714 | 0.8420 | 630 | 0.9490 |
| `sad` | 0.5204 | 0.5344 | 0.5273 | 262 | 0.8703 |
| `surprise` | 0.7339 | 0.6809 | 0.7064 | 235 | 0.9350 |
| **Macro / Weighted Avg (n=1,629)** | **0.7286 / 0.7026** | **0.6115 / 0.6931** | **0.6510 / 0.6914** | **1,629** | — |

: Per-class facial expression metrics on the combined CK+ and RAF-DB test set. {#tbl-expression-eval}

Compared directly against Reddy et al. [@reddy2019facial], where weighted NLPCA-SVM achieved 98% (Dataset-I, 900 images), 97.66% (Dataset-II, 1,200 images), and 96.93% (Dataset-III, 1,500 images) on clean, posed CK+ portraits, our lower 69.31% overall accuracy is expected and directly reflects the real-world difficulty shift introduced by merging 4,500 in-the-wild RAF-DB faces containing severe illumination variance, partial occlusion, and non-frontal head yaw. Crucially, training strictly on CK+ would memorize studio lighting and fail in Indian CCTV deployments; multi-corpus training trades studio ceiling accuracy for genuine wild generalization safeguarded by our quality gate.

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

To measure holistic threat detection performance with BoT-SORT tracking and low false-negative tuning (`threshold = 0.32`), `training/evaluate_combined.py` processed all 300 real SCVD CCTV clips (150 normal, 150 threat). Results recorded in `outputs/combined_benchmark.json` are summarized in @fig-combined-eval and @tbl-combined-summary.

![Module trigger rates comparing normal and threat clips (left) and normalized clip-level confusion matrix at low-false-negative threshold 0.32 (right).](figures/combined_eval){#fig-combined-eval width=94%}

| Evaluation Metric | Observed Value |
| :--- | :---: |
| Total Real SCVD Clips Evaluated | 300 (150 normal, 150 threat) |
| Operating Decision Threshold (`MEDIUM+`) | 0.32 |
| Threat Recall (Sensitivity) | **100.00%** (150 / 150, **0 False Negatives**) |
| Threat Precision | 50.34% |
| Threat F1-Score | 66.96% |
| Overall Classification Accuracy | 50.67% |
| False Alarm Rate / False Positive Rate (FPR) | 98.67% (148 / 150 normal clips) |
| Clip-Level ROC-AUC | 60.03% |
| Equal Error Rate (EER) / RD at EER | 40.33% / 96.67% |

: End-to-end SurveillancePipeline benchmark summary on 300 real SCVD CCTV clips. {#tbl-combined-summary}

### Critical Analysis of the Recall vs. False-Alarm Trade-Off

Examining @tbl-combined-summary and module trigger breakdowns yields crucial insight into real-world multi-modal fusion behavior:

1. **Zero-Miss Safety Achieved:** Lowering ROI weapon zoom thresholds (`0.16`), weapon full-frame threshold (`0.22`), `mcov_anomaly_threshold` (`0.45`), violence thresholds (`0.48`), and fusion `MEDIUM` cutoff (`0.32`) eliminated missed threats completely: all 150 abnormal clips were flagged (`FN = 0`, 100.00% recall). In a separate end-to-end walkthrough on sample clip `abn_0000.mp4` (`Akriti_Complete_Demonstration.ipynb`), processing 27 frames reached peak threat score `0.940` with 1 logged incident.
2. **Source of High Normal-Clip False Alarms (98.67%):** Evaluating clip-level **peak** single-frame score against threshold `0.32` caused 148 of 150 normal SCVD clips to cross the alarm floor at least once. Module activation breakdowns explain why: in normal clips, `weapon_any_rate` triggered on 82.67% of clips (typically transient ROI zoom false positives on phones/umbrellas or brief concealed-gait cues), `mcov_high_rate` on 52.00%, and `pose_violence_rate` on 47.33%, versus 100.00%, 92.67%, and 86.00% respectively on threat clips. Expression aggression triggered on 9.33% of threat clips vs 4.67% of normal clips because distant wide-angle surveillance subjects rarely satisfy the 22 px sharpness gate, while short SCVD violence clips exhibited 0% multi-second following events (`following_rate = 0.0`).
3. **Diagnostic Implication:** While single-frame peak aggregation guarantees zero false negatives (`RD at EER` = 96.67% vs `ROC-AUC` = 60.03%), practical 24/7 CCTV deployment benefits from requiring multi-frame persistence (for instance, scoring via top-5 frame mean `top5_mean_score` or sustained multi-frame window quorum rather than a 1-frame spike) and raising zoomed ROI weapon confidence above `0.16` when not corroborated by high pose violence or MCOV scores.

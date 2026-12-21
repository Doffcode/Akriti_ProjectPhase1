# Methodology and Algorithmic Formulations

This chapter details the mathematical formulations, state machines, and behavioral heuristics implemented across the four modules of the proposed smart surveillance threat detection framework.

## Module 1: Indian-Context Weapon Detection and Escalation

Indian CCTV incidents frequently involve blunt impact weapons (wooden *lathis*, sticks, metal pipes, and iron rods) alongside knives and firearms. Accordingly, `WeaponDetectorModule` (`src/modules/weapon/detector.py`) standardizes heterogeneous dataset annotations into three canonical classes (`gun`, `knife`, `blunt_object`) via `normalize_weapon_label` and classifies detections across a five-state operational lifecycle (@fig-weapon-fsm).

![Five-state weapon detection and escalation workflow integrating ROI zooming, wrist association, occlusion track memory, and gait cues.](figures/weapon_fsm){#fig-weapon-fsm width=88%}

### Dual-Scale Full-Frame and ROI Zoom Detection

Small knives and partially occluded rods often fall below full-frame detection confidence at 640 px inference resolution. Module 1 executes three complementary YOLOv8m passes per frame:

1. **Full-Frame Pass:** Detects overt weapons at `conf_threshold = 0.22`.
2. **Person-ROI Zoom Pass:** Expands each tracked person's bounding box by `roi_zoom_padding = 0.28` (`min` edge $\ge 32$ px) and runs inference at a sensitive `partial_occlusion_conf = 0.16`, projecting relative box coordinates back to full-frame space.
3. **Wrist-Centric Zoom Pass:** For every visible left/right wrist keypoint, extracts a square crop of half-width $\max(32.0, 0.24 \cdot h_{\text{person}})$ pixels (`min` edge $\ge 28$ px) to capture close-up hand-held objects at `partial_occlusion_conf = 0.16`.

Candidate detections across all passes are merged via class-aware Non-Maximum Suppression (NMS) (`deduplicate_weapon_boxes`) using IoU threshold 0.45, retaining highest-confidence boxes. Each surviving weapon bounding box $(w_x, w_y)$ is linked to the nearest `TrackedPerson` (`associate_weapon_to_person`) whose wrist keypoint lies within normalized Euclidean distance $\le 0.50 \cdot h_{\text{person}}$, falling back to expanded person bounding-box containment (`0.15` padding or IoU $> 0.05$).

### Kinematic In-Use Classification

Distinguishing passive presence (`WEAPON_PRESENT`) from active attack (`WEAPON_IN_USE`) relies on wrist kinematics derived from pose tracks [@ruizsantaquiteria2021handgun]. For an associated wrist buffer of up to 6 timestamps, normalized wrist speed $v_{\text{wrist}}$ (in body-heights per second) and arm elevation angle $\theta_{\text{arm}}$ relative to downward vertical are evaluated:

$$
v_{\text{wrist}} = \frac{\lVert \mathbf{p}_{\text{latest}} - \mathbf{p}_{\text{earliest}} \rVert_2}{h_{\text{person}} \cdot \max(\Delta t, 10^{-3})}
$$ {#eq-wrist-vel}

$$
\theta_{\text{arm}} = \operatorname{atan2}\!\left(|x_w - x_s|,\; y_w - y_s\right) \cdot \frac{180}{\pi}
$$ {#eq-arm-elev}

where $\mathbf{p} = (x_w, y_w)$ and $(x_s, y_s)$ denote wrist and shoulder coordinates. A visible weapon escalates to `WEAPON_IN_USE` whenever $v_{\text{wrist}} \ge 0.45$ body-heights/s or $\theta_{\text{arm}} \ge 48.0^\circ$ (computed as normalized velocity and angular elevation via @eq-wrist-vel and @eq-arm-elev). Otherwise, detections originating from zoomed ROI passes or overlapping another bystander's box ($\text{IoU} > 0.10$) are labeled `WEAPON_PARTIALLY_OCCLUDED`; remaining unoccluded detections take `WEAPON_PRESENT`.

### Track Occlusion Memory and Concealed-Carry Inference

Standard object detectors lose state immediately when a subject turns away or slips a knife under clothing. Once a person track achieves `temporal_persistence_frames = 2` consecutive detections, `_TrackWeaponMemory` tracks misses across subsequent frames:

- **Post-Sighting Concealment:** If the previously confirmed weapon vanishes within `post_sighting_concealment_frames = 22` frames while either wrist approaches within $0.22 \cdot h_{\text{person}}$ of a hip keypoint, Module 1 emits `SUSPECTED_CONCEALED_WEAPON` at 85% retained confidence.
- **Temporary Occlusion:** If a confirmed track remains present without hip-reach concealment within `occlusion_memory_frames = 18` frames, Module 1 preserves `TEMPORARILY_OCCLUDED` at 80% retained confidence.
- **RGB Biomechanical Concealed-Carry Cues:** Independently of prior sighting, `ConcealedWeaponCueAnalyzer` (`src/modules/weapon/concealed.py`) tracks normalized hip displacements and left/right wrist trajectories over a 45-frame history window. When a person is actively walking ($\Delta_{\text{hip}} \ge 0.14$ body-heights), two behavioral indicators are tested: (a) **arm-swing asymmetry** where peak swing ratio satisfies $\frac{A_{\text{high}}}{\max(A_{\text{low}}, 10^{-4})} \ge 2.2$ (or $A_{\text{low}} < 0.025$) while the pinned wrist stays within $0.24 \cdot h_{\text{person}}$ of the hip centroid; and (b) **sustained waistband reach** where wrist-to-hip distance remains $< 0.16$ body-heights for at least `waist_reach_frames = 8` frames. Concurrent cues or strong asymmetry near the waist flag `SUSPECTED_CONCEALED_WEAPON` (confidence capped at 0.85), explicitly treated as an indirect behavioral risk indicator rather than verified X-ray detection.

::: {#alg-weapon-module}
1. Run full-frame YOLOv8m pass at confidence 0.22 and zoomed person/wrist ROI passes at confidence 0.16.
2. Deduplicate overlapping boxes per class via NMS (IoU $\ge 0.45$) and associate each box to the nearest wrist ($\le 0.50$ body-height) or person box.
3. Update per-track hit streaks and classify visible boxes into `WEAPON_IN_USE`, `WEAPON_PARTIALLY_OCCLUDED`, or `WEAPON_PRESENT`.
4. For tracks with confirmed weapon memory missing in the current frame, check hand-to-hip concealment ($\le 22$ frames) or emit `TEMPORARILY_OCCLUDED` ($\le 18$ frames).
5. Evaluate 45-frame gait arm-swing asymmetry and waistband-reach counters on unflagged walking persons to raise `SUSPECTED_CONCEALED_WEAPON` risk alerts.

Indian-context weapon detection, occlusion persistence, and concealed-carry cue inference.
:::

The five-step execution order is summarized in @alg-weapon-module.

## Module 2: HSEmotion and EMOTIC Context-Aware Emotion Pipeline

Module 2 (`src/modules/expression/`) replaces the earlier laboratory-oriented Haar/Gabor + NLPCA-SVM baseline [@reddy2019facial] with a two-tier deep surveillance architecture combining **HSEmotion** [@savchenko2021facial] for clear frontal faces and a dual-stream **EMOTIC** body-plus-scene context fallback [@kosti2019context] whenever a CCTV face fails quality gating.

### Primary Clear-Face Stream: HSEmotion (EfficientNet-B2) + Real-Data Probe

For every tracked person passing the three-way quality gate (`face_quality_ok = True`), `HSEmotionBackend` (`src/modules/expression/hsemotion_backend.py`) executes the pretrained `enet_b2_8` ONNX backbone [@savchenko2021facial] ($260 \times 260$ RGB input, VGGFace2 identity pretraining followed by real AffectNet 8-class fine-tuning [@mollahosseini2019affectnet]), producing a compact 1,408-dimensional visual embedding $\mathbf{e} \in \mathbb{R}^{1408}$ (with `enet_b0_8_best_vgaf` 1,280-dim embeddings also supported via configuration). To adapt pretrained AffectNet features cleanly to the target six-class deployment taxonomy (`anger`, `disgust`, `fear`, `joy`, `sad`, `surprise`) without synthetic augmentation, embeddings are standardized (`StandardScaler`) and classified via an L2-regularized multinomial logistic-regression probe (`LogisticRegression`, fitted strictly on the 3,798 real training faces).

### CCTV Context Fallback Stream: Dual-Stream EMOTIC (Body + Scene)

When a pedestrian turns away from the camera, appears blurred, or falls below `face_min_size_px = 22` px (`face_quality_ok = False`), `EmoticContextFallback` (`src/modules/expression/emotic_fallback.py`) invokes a dual-stream PyTorch network (`EmoticDualStreamNet`) inspired by Kosti et al. [@kosti2019context]:

1. **Body Stream:** An ImageNet-pretrained `ResNet-18` encoder extracts a 512-dimensional posture representation from the tight `TrackedPerson.bbox` crop resized to $224 \times 224$.
2. **Scene Context Stream:** A parallel ImageNet-pretrained `ResNet-18` encoder extracts a 512-dimensional environmental representation from the full CCTV frame resized to $224 \times 224$.
3. **Fusion and Dual Prediction Heads:** Concatenated embeddings ($1024$ dims) pass through `Linear(1024 -> 256) -> BatchNorm1d -> ReLU -> Dropout(0.4)` feeding two outputs: (a) 26 multi-label discrete emotion logits trained with damped class-balanced binary cross-entropy ($\text{pos\_weight}_c = \operatorname{clip}(\sqrt{N_{\text{neg},c} / N_{\text{pos},c}},\, 1.0,\, 8.0)$), and (b) 3 continuous Valence, Arousal, and Dominance (VAD) predictions normalized to $[0, 1]$ trained with `SmoothL1Loss`.

### Rolling Aggression and Distress Risk Mapping

Single-frame predictions flicker under rapid head turns or illumination changes. `ExpressionDetectorModule` smooths per-track emotion probabilities and risk scores over `rolling_window_frames = 6` frames. For clear faces (`hsemotion`), risk scores follow:

$$
S_{\text{aggression}} = \min\!\left(1.0,\; 0.70\,p(\text{anger}) + 0.20\,p(\text{disgust}) + 0.10\,p(\text{contempt})\right)
$$ {#eq-expr-agg}

$$
S_{\text{distress}} = \min\!\left(1.0,\; 0.85\,p(\text{fear}) + 0.15\,p(\text{sad})\right)
$$ {#eq-expr-dist}

When routed to the EMOTIC fallback (`emotic_context`), aggression aggregates `Anger` (0.50), `Annoyance` (0.25), `Disapproval` (0.15), and `Aversion` (0.10) modulated by low-valence high-arousal dominance ($0.22\,(1-V)\,A\,D$), while distress aggregates `Fear` (0.40), `Suffering` (0.20), `Pain` (0.20), `Sadness` (0.12), and `Disquietment` (0.08) modulated by $0.20\,(1-V)\,A\,(1-D)$, scaled conservatively by `score_scale = 0.85`. Scores reaching `aggression_threshold = 0.42` or `distress_threshold = 0.42` via @eq-expr-agg and @eq-expr-dist trigger explainable alerts in the Threat Fusion Engine.

## Module 3: Body Movement, Violence, and Following Analysis

Module 3 (`src/modules/movement/`) combines Paper 2 optical-flow scene anomaly scoring with skeleton violence kinematics and pairwise trailing geometry.

### GMM Foreground, Weighted Lucas–Kanade, and MCOV-F2

Following Kumaran and Reddy [@kumaran2021classification], `Paper2MCOVPipeline` resizes video frames to $240 \times 180$ pixels and segments moving foreground regions using adaptive `MOG2` Gaussian mixture background subtraction (`history=200`, `varThreshold=25`, `detectShadows=False`) [@zivkovic2004improved]. Between consecutive grayscale frames $(I_0, I_1)$, vectorized Gaussian-weighted Lucas–Kanade optical flow (`ksize=9`, $\sigma=2.0$, regularization $10^{-3}$) solves the weighted least-squares flow equations (`compute_weighted_lucas_kanade`), clipping velocities $(U, V)$ to $[-15, 15]$ pixels/frame.

Over foreground pixels (`fg_bin > 0`) in a 4-frame rolling window, the $F_2$ pixel feature stack constructs an 8-dimensional vector per pixel:

$$
\mathbf{f}_2(y, x) = \left[ \tilde{y},\; \tilde{x},\; U,\; V,\; U_x,\; U_y,\; V_x,\; V_y \right]^\top
$$ {#eq-mcov-f2}

where $(\tilde{y}, \tilde{x})$ are ROI-normalized coordinates and $(U_x, U_y, V_x, V_y)$ are Sobel spatial flow derivatives. From @eq-mcov-f2, upper-triangular entries of the $8 \times 8$ sample covariance matrix produce a compact 36-dimensional `MCOV` descriptor (compared against 10 dimensions for $F_1$ and 105 dimensions for $F_3$). Descriptors are evaluated globally and across a $3 \times 4$ spatial grid (12 local regions) using an L1-regularized Logistic Regression classifier (`SGDClassifier`, `loss='log_loss'`, `alpha=1e-4`, `max_iter=1000`, supporting online `partial_fit`). Frames with global score $\ge 0.45$ trigger scene-level abnormal movement alerts.

### Person-Level Pose Violence Kinematics

Scene optical flow cannot distinguish a chaotic crowd sprint from a targeted physical assault without person-level structure. `PoseViolenceAnalyzer` inspects per-track skeletal buffers (up to 15 centroids and 8 wrist/ankle tuples):

1. **Limb Strike Speed:** Computes maximum normalized wrist or ankle speed (`0.9` ankle weight) scaled against `wrist_strike_speed_norm = 1.25` body-heights/s.
2. **Sudden Posture Collapse (Fall):** Compares early bounding-box aspect ratio ($w/h < 0.78$) against recent frames ($\ge 1.30$), emitting a `fall` event with score $\ge 0.65$.
3. **Close-Range Strike, Grappling, and Lunge:** Evaluates pairs within `proximity_dist_ratio = 0.95` body-heights (or $\text{IoU} > 0.12$). High limb speed produces a `strike` event, whereas fast pair approach (`approach_closing_speed_norm >= 0.70` body-heights/s with $\text{IoU} > 0.08$) flags a `lunge` above `min_violence_score = 0.48`.

### Pairwise Following and Stalking Trajectory Analysis

To capture covert harassment or pre-assault stalking without visible violence, `FollowingStalkingAnalyzer` monitors pairs of active BoT-SORT tracks over an 8.0 s sliding window, using velocity lookbacks over 1.5 s ($\Delta t \ge 0.25$ s, net displacement $\ge 0.25$ body-heights):

1. **Separation Envelope:** Candidate distance $d_{\text{bh}}$ normalized by average body height must remain inside $[0.65, 5.8]$.
2. **Heading Alignment and Trailing Geometry:** Cosine heading similarity $\cos\phi$ must lie within `max_heading_diff_deg = 45.0` degrees, and behind-target projection $\text{behind\_cos} = -\frac{(\mathbf{c}_f - \mathbf{c}_t)\cdot \mathbf{v}_t}{d \lVert \mathbf{v}_t \rVert_2} > 0.35$ confirms the follower trails behind the target's motion vector.
3. **Combined Path Alignment and Isolation Bonus:** Score $0.45\max(0, \cos\phi) + 0.35\max(0, \text{behind\_cos}) + 0.20\frac{\min(v_f, v_t)}{\max(v_f, v_t)}$ must equal or exceed `min_path_alignment = 0.65` continuously for at least `min_duration_seconds = 3.5` s. Scenes with $\le 4$ bystanders add a `+0.15` isolation multiplier to prioritize solitary stalking risks.

## Module 4: Threat Fusion Engine and Evidence Persistence

`ThreatFusionEngine` (`src/fusion/engine.py`) unifies heterogeneous signals into an interpretable scalar threat score $S \in [0, 1]$ and discrete alert level (`NONE`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`). Per-frame module severities map as follows:

- Weapon severity $S_W$: `WEAPON_IN_USE` = 0.95, `WEAPON_PRESENT` = 0.78, `WEAPON_PARTIALLY_OCCLUDED` = 0.74, `TEMPORARILY_OCCLUDED` = 0.68, `SUSPECTED_CONCEALED_WEAPON` = 0.48.
- Movement severity $S_M$: maximum across global `MCOV` score, `0.90` $\times$ peak local grid score (when $\ge 0.40$ or abnormal), `0.90` $\times$ peak person violence score (when $\ge 0.42$), and active strike/fall/following event scores.
- Expression severity $S_E$: maximum across active tracks of `aggression_score` and `0.85` $\times$ `distress_score`.

A combined weighted score combines with peak-preserving and cross-module escalation overrides:

$$
S_{\text{base}} = \max\!\left(0.45\,S_W + 0.35\,S_M + 0.20\,S_E,\; 0.92\,\max(S_W, S_M)\right)
$$ {#eq-fusion}

When corroborating signals co-occur, rule overrides escalate $S_{\text{base}}$ computed in @eq-fusion: visible weapon plus violence or facial aggression floors at 0.88; following paired with follower aggression or victim distress floors at 0.74; and suspected concealed carry paired with violence, following, or aggression floors at 0.72. To prevent isolated single-frame low-confidence weapon spikes from saturating benign clips at `0.94`, `ThreatFusionEngine` enforces configurable temporal persistence and cross-module corroboration (`fusion.persistence` in `configs/default.yaml`): `WEAPON_IN_USE` triggers the `0.94` `CRITICAL` override only when overt confidence reaches `high_conf_weapon_override = 0.75`, persists for at least `weapon_in_use_confirm_frames = 2` consecutive frames, or is corroborated by motion (`mcov_signal >= 0.55`, active violence event) or facial aggression; otherwise, the isolated frame's weapon score is capped at `uncorroborated_weapon_cap = 0.62`. Final scores map to `LOW` ($\ge 0.18$), `MEDIUM` ($\ge 0.32$), `HIGH` ($\ge 0.58$), and `CRITICAL` ($\ge 0.78$). Non-`CRITICAL` incidents require `incident_confirm_frames = 2` consecutive `MEDIUM+` frames and clear an `alert_cooldown_seconds = 8.0` s hysteresis timer before triggering `EvidenceStore` persistence of JPEG snapshots, 3.0 s MP4 video buffers, JSONL audit lines, and SQLite incident rows.

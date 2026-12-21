# System Architecture and Design

To allow independent ablation, selective operator activation, and deterministic integration across heterogeneous detectors, the proposed intelligent threat detection framework adopts a four-tier decoupled architecture (@fig-architecture). Rather than duplicating human detection across separate neural models, a single shared tracking core extracts person bounding boxes, 17-point COCO skeletons, and quality-filtered face crops once per frame, distributing an immutable `FrameContext` contract to three parallel analytical modules and downstream Threat Fusion Engine.

![Four-tier modular architecture connecting the shared tracking backbone, analytical modules, Threat Fusion Engine, and storage/dashboard interfaces.](figures/architecture){#fig-architecture width=80%}

## Shared Tracking Core and Data Contracts

All video inputs—uploaded files, Real-Time Streaming Protocol (RTSP) network feeds, or local camera streams—pass through `VideoSource` normalized to a maximum frame width of 1280 px and a target sampling rate of 15 Frames Per Second (FPS). Frame sampling reduces redundant computation between consecutive CCTV frames while retaining sub-second temporal resolution for strike kinematics and weapon swings.

Within `PersonTrackerPose` (`src/core/tracker.py`), Ultralytics `YOLOv8n-Pose` runs joint human detection (`classes=[0]`, confidence threshold 0.25) and 17-Keypoint (KP) estimation on CUDA GPUs when available or Central Processing Unit (CPU) fallback. To combine motion and appearance association while preserving unique pedestrian identifiers across occlusions, bounding boxes are linked using BoT-SORT configured in `configs/botsort_reid.yaml` [@aharon2022bot]:

- `track_high_thresh`: 0.25 and `track_low_thresh`: 0.1 for two-stage association across blurred frames.
- `new_track_thresh`: 0.25 with `track_buffer` set to 45 frames (3.0 s at 15 FPS) so briefly occluded pedestrians retain their original IDs.
- `match_thresh`: 0.8, `proximity_thresh`: 0.5, and `appearance_thresh`: 0.8 (`with_reid: True`) to combine geometric overlap and appearance embeddings.
- `gmc_method`: `none` for fixed wall/ceiling CCTV mounts (configurable to `sparseOptFlow` for pan-tilt-zoom cameras).

Standardized schemas (`src/core/schemas.py`) isolate inter-module communication:

1. `TrackedPerson`: stores persistent `track_id`, `BBox`, detection confidence, `(17, 3)` `Keypoints`, extracted `face_bbox`, `face_crop`, and Boolean `face_quality_ok`.
2. `WeaponDetection`: encapsulates class label (`gun`, `knife`, `blunt_object`, or `concealed_suspect`), confidence, finite-state `WeaponState`, `bbox`, linked `track_id`, `is_partial`, `concealed_cues`, and human-readable `reason`.
3. `ExpressionResult`: captures `track_id`, dominant emotion, probability dictionary across canonical emotions (`anger`, `contempt`, `disgust`, `fear`, `joy`, `neutral`, `sad`, `surprise`), rolling `aggression_score`, rolling `distress_score`, `quality_ok`, and `backend_used` (`hsemotion`, `emotic_context`, `nlpca_svm`, or `quality_gated`).
4. `MovementResult`: holds `mcov_global_score`, `mcov_abnormal` flag, `3x4` `mcov_grid_scores`, `person_violence_scores`, `ViolenceEvent` records, and `FollowingEvent` records.
5. `PipelineResult`: unifies frame index, timestamp, calibrated `ThreatLevel` (`NONE`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), continuous `threat_score`, module outputs, active textual reasons, and optional `IncidentEvent`.

## Quality-Gated Face Extraction Pipeline

Surveillance cameras rarely provide portrait-quality faces. Applying expression classification to tiny, motion-blurred, or back-facing heads yields erratic probability spikes. `PersonTrackerPose._extract_face` enforces a two-tier localization and quality-gating cascade:

1. **Pose-Guided Head Bounding:** When at least two upper-head keypoints (nose, left/right eyes, left/right ears at confidence $\ge 0.25$) are visible, the head span and centroid define a tight crop expanded dynamically to cover forehead and chin regions.
2. **Cascade Fallback:** If pose head keypoints are absent on a person taller than 50 px, a classical boosted object detection cascade [@violarapid] scans the upper 34% of the person bounding box.
3. **Three-Way Quality Gate and Context Routing:** A candidate `face_crop` receives `face_quality_ok = True` only if (a) its minimum spatial edge meets `face_min_size_px` (22 px), (b) its Laplacian variance sharpness equals or exceeds `face_blur_min_laplacian` (15.0), and (c) shoulder/nose geometry satisfies non-collapsed width (> 10 px between shoulder keypoints when detected). Clear frontal faces route to the primary **HSEmotion** ONNX backend (`backend_used = "hsemotion"`), whereas persons failing any face check seamlessly route to the **EMOTIC** dual-stream body-plus-scene context fallback (`backend_used = "emotic_context"`) using `TrackedPerson.bbox` and full-frame context. If both face and context backends are disabled or a body box is too small (< 12 px), the track is marked `quality_gated`.

## End-to-End Execution Flow and Module Isolation

@fig-fusion-flow illustrates frame-level coordination inside `SurveillancePipeline` (`src/fusion/pipeline.py`). Each module subclasses `BaseModule`, exposing an `enabled` boolean flag, `reset()` lifecycle hook for clearing temporal buffers between streams, and `process(ctx)` inference method.

![Frame execution sequence from VideoSource through shared BoT-SORT tracking, parallel modules, Threat Fusion Engine, and EvidenceStore persistence.](figures/fusion_flow){#fig-fusion-flow width=74%}

Because `SurveillancePipeline.set_module_enabled()` toggles `weapon`, `expression`, or `movement` independently without altering upstream person tracking, operators can isolate individual threat detectors at runtime via CLI flags (`--mode weapon|expression|movement|full`) or web UI checkboxes. Meanwhile, a `RollingFrameBuffer` retains the preceding 45 annotated frames (3.0 s pre-event context at 15 FPS) so triggered incidents automatically archive JPEG keyframes and pre-event MP4 clips via `EvidenceStore`.

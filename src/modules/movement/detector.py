"""Module 3 runner: Paper 2 MCOV Crowd/Local Anomaly + Pose Violence + Following/Stalking."""

from __future__ import annotations

from typing import Any

from src.core.config import PROJECT_ROOT
from src.core.schemas import FrameContext, MovementResult
from src.modules.base import BaseModule

from .following import FollowingStalkingAnalyzer
from .mcov import Paper2MCOVPipeline
from .violence import PoseViolenceAnalyzer


class MovementDetectorModule(BaseModule):
    """Combines scene-level MCOV anomaly (Paper 2), pose violence kinematics, and following detection."""

    name = "movement"

    def __init__(self, cfg: dict[str, Any]) -> None:
        mcfg = cfg.get("modules", {}).get("movement", {})
        super().__init__(enabled=bool(mcfg.get("enabled", True)))

        self.mcov_thresh = float(mcfg.get("mcov_anomaly_threshold", 0.62))
        weights_path = PROJECT_ROOT / mcfg.get("mcov_weights_path", "weights/movement_mcov_lr.joblib")
        if weights_path.exists():
            self.mcov = Paper2MCOVPipeline.load(weights_path)
        else:
            self.mcov = Paper2MCOVPipeline(
                window_frames=int(mcfg.get("mcov_window_frames", 4)),
                feature_mode=str(mcfg.get("mcov_feature_mode", "F2")),
                grid_rows=int(mcfg.get("mcov_grid_rows", 3)),
                grid_cols=int(mcfg.get("mcov_grid_cols", 4)),
            )

        vcfg = mcfg.get("violence_kinematics", {})
        self.violence_enabled = bool(vcfg.get("enabled", True))
        self.violence = PoseViolenceAnalyzer(
            wrist_strike_speed_norm=float(vcfg.get("wrist_strike_speed_norm", 1.65)),
            approach_closing_speed_norm=float(vcfg.get("approach_closing_speed_norm", 0.90)),
            proximity_dist_ratio=float(vcfg.get("proximity_dist_ratio", 0.85)),
            fall_aspect_ratio=float(vcfg.get("fall_aspect_ratio", 1.35)),
            min_violence_score=float(vcfg.get("min_violence_score", 0.58)),
        )

        fcfg = mcfg.get("following", {})
        self.following_enabled = bool(fcfg.get("enabled", True))
        self.following = FollowingStalkingAnalyzer(
            window_seconds=float(fcfg.get("window_seconds", 8.0)),
            min_duration_seconds=float(fcfg.get("min_duration_seconds", 5.0)),
            min_dist_bh=float(fcfg.get("min_distance_body_heights", 0.7)),
            max_dist_bh=float(fcfg.get("max_distance_body_heights", 5.5)),
            max_heading_diff_deg=float(fcfg.get("max_heading_diff_deg", 42.0)),
            min_path_alignment=float(fcfg.get("min_path_alignment", 0.68)),
            isolation_bystander_threshold=int(fcfg.get("isolation_bystander_threshold", 4)),
        )

    def reset(self) -> None:
        self.mcov.reset()
        self.violence.reset()
        self.following.reset()

    def process(self, ctx: FrameContext) -> MovementResult:
        if not self.enabled:
            return MovementResult()

        g_score = 0.0
        grid_scores: list[list[float]] = []
        mcov_abnormal = False

        g_vec, grid_vecs = self.mcov.step_descriptors(ctx.frame_bgr)
        if g_vec is not None and self.mcov.is_fitted:
            g_score = self.mcov.score_descriptor(g_vec)
            mcov_abnormal = g_score >= self.mcov_thresh
            if grid_vecs is not None:
                grid_scores = [[self.mcov.score_descriptor(v) for v in row] for row in grid_vecs]

        person_scores, violence_events = self.violence.analyze(ctx) if self.violence_enabled else ({}, [])
        following_events = self.following.analyze(ctx) if self.following_enabled else []

        return MovementResult(
            mcov_global_score=g_score,
            mcov_abnormal=mcov_abnormal,
            mcov_grid_scores=grid_scores,
            person_violence_scores=person_scores,
            violence_events=violence_events,
            following_events=following_events,
        )

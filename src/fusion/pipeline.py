"""Unified SurveillancePipeline coordinating Core + Modules 1, 2, 3 + Fusion + Evidence."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.schemas import MovementResult, PipelineResult
from src.core.tracker import PersonTrackerPose
from src.core.video import RollingFrameBuffer
from src.modules.expression import ExpressionDetectorModule
from src.modules.movement import MovementDetectorModule
from src.modules.weapon import WeaponDetectorModule

from .engine import ThreatFusionEngine
from .evidence import EvidenceStore
from .visualizer import annotate_frame


class SurveillancePipeline:
    """Integrates shared tracking core with all three independent modules and threat fusion."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.tracker = PersonTrackerPose(cfg)
        self.weapon_mod = WeaponDetectorModule(cfg)
        self.expression_mod = ExpressionDetectorModule(cfg)
        self.movement_mod = MovementDetectorModule(cfg)
        self.fusion = ThreatFusionEngine(cfg)
        self.evidence = EvidenceStore(cfg)

        fps = float(cfg.get("system", {}).get("target_fps", 15))
        pre_s = float(cfg.get("system", {}).get("pre_event_seconds", 3.0))
        self.frame_buffer = RollingFrameBuffer(maxlen=max(10, int(round(fps * pre_s))))

    def set_module_enabled(self, module_name: str, enabled: bool) -> None:
        mod_map = {
            "weapon": self.weapon_mod,
            "expression": self.expression_mod,
            "movement": self.movement_mod,
        }
        if module_name not in mod_map:
            raise ValueError(f"Unknown module: {module_name}")
        mod_map[module_name].enabled = enabled

    def reset(self) -> None:
        self.tracker.reset()
        self.weapon_mod.reset()
        self.expression_mod.reset()
        self.movement_mod.reset()
        self.fusion.reset()

    def process_frame(
        self, frame_bgr: np.ndarray, frame_idx: int, timestamp_sec: float, fps: float = 15.0
    ) -> tuple[PipelineResult, np.ndarray]:
        ctx = self.tracker.process_frame(frame_bgr, frame_idx, timestamp_sec, fps)
        weapons = self.weapon_mod.process(ctx) if self.weapon_mod.enabled else []
        expressions = self.expression_mod.process(ctx) if self.expression_mod.enabled else []
        movement = self.movement_mod.process(ctx) if self.movement_mod.enabled else MovementResult()

        level, score, reasons, incident = self.fusion.evaluate(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            weapons=weapons,
            expressions=expressions,
            movement=movement,
        )
        res = PipelineResult(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            threat_level=level,
            threat_score=score,
            persons_count=len(ctx.persons),
            weapons=weapons,
            expressions=expressions,
            movement=movement,
            active_reasons=reasons,
            incident=incident,
        )
        annotated = annotate_frame(ctx, res)
        self.frame_buffer.append(annotated)

        if incident is not None:
            res.incident = self.evidence.record(incident, annotated, self.frame_buffer, fps=fps)

        return res, annotated

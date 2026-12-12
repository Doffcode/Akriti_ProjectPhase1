"""Module 2 runner: Quality-gated Facial Expression & Aggression/Distress Detector."""

from __future__ import annotations

from collections import deque
from typing import Any

from src.core.config import PROJECT_ROOT, resolve_device
from src.core.schemas import ExpressionResult, FrameContext
from src.modules.base import BaseModule

from .pipeline import Paper1EmotionPipeline


class ExpressionDetectorModule(BaseModule):
    """Scores per-person facial aggression (anger/disgust) and distress (fear) via Paper 1."""

    name = "expression"

    def __init__(self, cfg: dict[str, Any]) -> None:
        ecfg = cfg.get("modules", {}).get("expression", {})
        super().__init__(enabled=bool(ecfg.get("enabled", True)))
        self.device = resolve_device(cfg.get("system", {}).get("device", "auto"))
        self.emotions = list(ecfg.get("emotions", ["anger", "disgust", "fear", "joy", "sad", "surprise"]))
        self.rolling_n = int(ecfg.get("rolling_window_frames", 10))
        self.weights_path = PROJECT_ROOT / ecfg.get("weights_path", "weights/expression_nlpca_svm.joblib")

        self._pipeline: Paper1EmotionPipeline | None = None
        if self.weights_path.exists():
            self._pipeline = Paper1EmotionPipeline.load(self.weights_path, device=self.device)

        self._history: dict[int, deque[dict[str, float]]] = {}

    def reset(self) -> None:
        self._history.clear()

    def process(self, ctx: FrameContext) -> list[ExpressionResult]:
        if not self.enabled:
            return []

        results: list[ExpressionResult] = []
        for person in ctx.persons:
            if not person.face_quality_ok or person.face_crop is None:
                results.append(
                    ExpressionResult(
                        track_id=person.track_id,
                        emotion="unknown",
                        scores={},
                        aggression_score=0.0,
                        distress_score=0.0,
                        quality_ok=False,
                        backend_used="quality_gated" if self._pipeline else "untrained",
                    )
                )
                continue

            if self._pipeline is None:
                results.append(
                    ExpressionResult(
                        track_id=person.track_id,
                        emotion="untrained",
                        scores={},
                        aggression_score=0.0,
                        distress_score=0.0,
                        quality_ok=False,
                        backend_used="untrained",
                    )
                )
                continue

            raw_scores = self._pipeline.predict_proba(person.face_crop)
            buf = self._history.setdefault(person.track_id, deque(maxlen=self.rolling_n))
            buf.append(raw_scores)

            avg_scores = {
                emo: sum(item.get(emo, 0.0) for item in buf) / len(buf)
                for emo in self.emotions
            }
            top_emo = max(avg_scores.items(), key=lambda kv: kv[1])[0]
            aggression = min(1.0, 0.75 * avg_scores.get("anger", 0.0) + 0.25 * avg_scores.get("disgust", 0.0))
            distress = min(1.0, 0.85 * avg_scores.get("fear", 0.0) + 0.15 * avg_scores.get("sad", 0.0))

            results.append(
                ExpressionResult(
                    track_id=person.track_id,
                    emotion=top_emo,
                    scores=avg_scores,
                    aggression_score=aggression,
                    distress_score=distress,
                    quality_ok=True,
                    backend_used="nlpca_svm",
                )
            )
        return results

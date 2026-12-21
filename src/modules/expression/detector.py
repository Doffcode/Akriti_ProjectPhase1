"""Module 2 runner: HSEmotion (Savchenko, 2021) + EMOTIC Body/Scene Context Fallback (Kosti et al., 2020)."""

from __future__ import annotations

from collections import deque
from typing import Any

from src.core.config import PROJECT_ROOT, resolve_device
from src.core.schemas import ExpressionResult, FrameContext
from src.modules.base import BaseModule

from .emotic_fallback import EmoticContextFallback
from .hsemotion_backend import HSEmotionBackend
from .pipeline import Paper1EmotionPipeline


class ExpressionDetectorModule(BaseModule):
    """Per-person aggression & distress detector with quality-gated EMOTIC context fallback."""

    name = "expression"

    def __init__(self, cfg: dict[str, Any]) -> None:
        ecfg = cfg.get("modules", {}).get("expression", {})
        super().__init__(enabled=bool(ecfg.get("enabled", True)))
        self.device = resolve_device(cfg.get("system", {}).get("device", "auto"))
        self.backend = str(ecfg.get("backend", "hsemotion")).strip().lower()
        self.emotions = list(
            ecfg.get("emotions", ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sad", "surprise"])
        )
        self.rolling_n = int(ecfg.get("rolling_window_frames", 6))

        self._hsemotion: HSEmotionBackend | None = None
        self._legacy_pipeline: Paper1EmotionPipeline | None = None
        self._emotic: EmoticContextFallback | None = None

        if self.backend == "hsemotion":
            model_name = str(ecfg.get("model_name", "enet_b0_8_best_vgaf"))
            engine = str(ecfg.get("engine", "onnx"))
            cal_rel = ecfg.get("calibration_path")
            cal_path = (PROJECT_ROOT / cal_rel) if cal_rel else None
            self._hsemotion = HSEmotionBackend(
                model_name=model_name,
                engine=engine,
                device=self.device,
                calibration_path=cal_path,
            )
        else:
            self.weights_path = PROJECT_ROOT / ecfg.get("weights_path", "weights/expression_nlpca_svm.joblib")
            if self.weights_path.exists():
                self._legacy_pipeline = Paper1EmotionPipeline.load(self.weights_path, device=self.device)

        fb_cfg = ecfg.get("emotic_fallback", {})
        if bool(fb_cfg.get("enabled", True)):
            fb_weights = PROJECT_ROOT / fb_cfg.get("weights_path", "weights/expression_emotic_context.pt")
            if fb_weights.exists():
                self._emotic = EmoticContextFallback(
                    weights_path=fb_weights,
                    device=self.device,
                    img_size=int(fb_cfg.get("img_size", 224)),
                    score_scale=float(fb_cfg.get("score_scale", 0.85)),
                )

        self._history: dict[int, deque[dict[str, float]]] = {}
        self._agg_history: dict[int, deque[float]] = {}
        self._dist_history: dict[int, deque[float]] = {}

    @property
    def is_ready(self) -> bool:
        return (self._hsemotion is not None) or (self._legacy_pipeline is not None)

    @property
    def has_emotic_fallback(self) -> bool:
        return self._emotic is not None

    # Backwards-compatible alias for health endpoint / callers inspecting legacy attribute
    @property
    def _pipeline(self) -> Any:
        return self._hsemotion if self._hsemotion is not None else self._legacy_pipeline

    def reset(self) -> None:
        self._history.clear()
        self._agg_history.clear()
        self._dist_history.clear()

    def _smooth(self, track_id: int, scores: dict[str, float], agg: float, dist: float) -> tuple[dict[str, float], float, float, str]:
        buf = self._history.setdefault(track_id, deque(maxlen=self.rolling_n))
        abuf = self._agg_history.setdefault(track_id, deque(maxlen=self.rolling_n))
        dbuf = self._dist_history.setdefault(track_id, deque(maxlen=self.rolling_n))

        buf.append(scores)
        abuf.append(float(agg))
        dbuf.append(float(dist))

        all_keys = sorted({k for item in buf for k in item})
        avg_scores = {k: sum(item.get(k, 0.0) for item in buf) / len(buf) for k in all_keys}
        avg_agg = min(1.0, sum(abuf) / len(abuf))
        avg_dist = min(1.0, sum(dbuf) / len(dbuf))
        top_emo = max(avg_scores.items(), key=lambda kv: kv[1])[0] if avg_scores else "unknown"
        return avg_scores, float(avg_agg), float(avg_dist), top_emo

    def process(self, ctx: FrameContext) -> list[ExpressionResult]:
        if not self.enabled:
            return []

        results: list[ExpressionResult] = []
        for person in ctx.persons:
            face_ready = bool(person.face_quality_ok and person.face_crop is not None)

            # 1. Primary clear-face path (HSEmotion or legacy NLPCA-SVM)
            if face_ready and self._hsemotion is not None:
                raw_scores = self._hsemotion.predict_proba(person.face_crop)  # type: ignore[arg-type]
                raw_agg, raw_dist = self._hsemotion.compute_risk_scores(raw_scores)
                avg_scores, agg, dist, top_emo = self._smooth(person.track_id, raw_scores, raw_agg, raw_dist)
                results.append(
                    ExpressionResult(
                        track_id=person.track_id,
                        emotion=top_emo,
                        scores=avg_scores,
                        aggression_score=agg,
                        distress_score=dist,
                        quality_ok=True,
                        backend_used="hsemotion",
                    )
                )
                continue

            if face_ready and self._legacy_pipeline is not None:
                raw_scores = self._legacy_pipeline.predict_proba(person.face_crop)  # type: ignore[arg-type]
                raw_agg = min(1.0, 0.75 * raw_scores.get("anger", 0.0) + 0.25 * raw_scores.get("disgust", 0.0))
                raw_dist = min(1.0, 0.85 * raw_scores.get("fear", 0.0) + 0.15 * raw_scores.get("sad", 0.0))
                avg_scores, agg, dist, top_emo = self._smooth(person.track_id, raw_scores, raw_agg, raw_dist)
                results.append(
                    ExpressionResult(
                        track_id=person.track_id,
                        emotion=top_emo,
                        scores=avg_scores,
                        aggression_score=agg,
                        distress_score=dist,
                        quality_ok=True,
                        backend_used="nlpca_svm",
                    )
                )
                continue

            # 2. CCTV fallback path when face is blurry, tiny, or turned away (EMOTIC body + scene)
            if self._emotic is not None and person.bbox.width >= 12 and person.bbox.height >= 12:
                raw_scores, raw_agg, raw_dist, fb_top, _ = self._emotic.predict(ctx.frame_bgr, person.bbox)
                if raw_scores:
                    avg_scores, agg, dist, top_emo = self._smooth(person.track_id, raw_scores, raw_agg, raw_dist)
                    results.append(
                        ExpressionResult(
                            track_id=person.track_id,
                            emotion=fb_top if fb_top != "unknown" else top_emo,
                            scores=avg_scores,
                            aggression_score=agg,
                            distress_score=dist,
                            quality_ok=True,
                            backend_used="emotic_context",
                        )
                    )
                    continue

            # 3. Neither face backend nor EMOTIC fallback available
            results.append(
                ExpressionResult(
                    track_id=person.track_id,
                    emotion="unknown" if self.is_ready else "untrained",
                    scores={},
                    aggression_score=0.0,
                    distress_score=0.0,
                    quality_ok=False,
                    backend_used="quality_gated" if self.is_ready else "untrained",
                )
            )
        return results

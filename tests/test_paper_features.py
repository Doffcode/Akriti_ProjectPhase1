"""Deterministic feature-dimension and mathematical contract checks for Paper 1 & Paper 2 pipelines."""

from __future__ import annotations

import numpy as np

from src.core.schemas import BBox, FrameContext, TrackedPerson
from src.modules.expression.detector import ExpressionDetectorModule
from src.modules.expression.emotic_fallback import EMOTIC_CATEGORIES, map_emotic_to_canonical
from src.modules.expression.features import build_gabor_bank, extract_gabor_features, extract_haar_la_features
from src.modules.expression.hsemotion_backend import HSEmotionBackend
from src.modules.movement.mcov import _mcov_vector_from_features, compute_weighted_lucas_kanade, extract_roi_feature_samples


def test_paper1_wavelet_and_gabor_feature_shapes() -> None:
    arr = np.zeros((64, 64), dtype=np.float32)
    haar_vec = extract_haar_la_features(arr, levels=2)
    assert haar_vec.shape == (16 * 16,)

    kernels = build_gabor_bank(scales=4, orientations=5)
    assert len(kernels) == 20
    gabor_vec = extract_gabor_features(arr, kernels, pool_size=(8, 8))
    assert gabor_vec.shape == (20 * 64,)


def test_hsemotion_and_emotic_risk_mapping() -> None:
    agg, dist = HSEmotionBackend.compute_risk_scores(
        {"anger": 0.8, "disgust": 0.1, "contempt": 0.1, "fear": 0.6, "sad": 0.2}
    )
    assert 0.58 <= agg <= 0.60
    assert 0.53 <= dist <= 0.55

    assert len(EMOTIC_CATEGORIES) == 26
    cat_probs = {c: 0.0 for c in EMOTIC_CATEGORIES}
    cat_probs["Anger"] = 0.9
    cat_probs["Annoyance"] = 0.6
    canonical, e_agg, e_dist, top = map_emotic_to_canonical(cat_probs, vad=(0.15, 0.9, 0.8), score_scale=0.85)
    assert top == "anger"
    assert e_agg > e_dist
    assert 0.0 < e_agg <= 1.0
    assert "anger" in canonical and "fear" in canonical


def test_expression_module_routes_face_vs_emotic_fallback() -> None:
    cfg = {"modules": {"expression": {"enabled": True, "backend": "hsemotion", "emotic_fallback": {"enabled": False}}}}
    mod = ExpressionDetectorModule(cfg)

    class _FakeHSE:
        def predict_proba(self, _face: np.ndarray) -> dict[str, float]:
            return {"anger": 0.9, "disgust": 0.0, "contempt": 0.0, "fear": 0.05, "sad": 0.05, "joy": 0.0, "neutral": 0.0, "surprise": 0.0}

        @staticmethod
        def compute_risk_scores(scores: dict[str, float]) -> tuple[float, float]:
            return HSEmotionBackend.compute_risk_scores(scores)

    class _FakeEmotic:
        def predict(self, _frame: np.ndarray, _bbox: BBox):
            return {"anger": 0.2, "fear": 0.7, "sad": 0.1}, 0.25, 0.62, "fear", {"valence": 2.0, "arousal": 8.0, "dominance": 2.5}

    mod._hsemotion = _FakeHSE()  # type: ignore[assignment]
    mod._emotic = _FakeEmotic()  # type: ignore[assignment]

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    ctx = FrameContext(
        frame_idx=0,
        timestamp_sec=0.0,
        frame_bgr=frame,
        fps=15.0,
        persons=[
            TrackedPerson(track_id=1, bbox=BBox(10, 10, 60, 110), conf=0.9, face_crop=np.zeros((32, 32, 3), dtype=np.uint8), face_quality_ok=True),
            TrackedPerson(track_id=2, bbox=BBox(80, 10, 130, 110), conf=0.9, face_crop=None, face_quality_ok=False),
        ],
    )
    out = mod.process(ctx)
    by_id = {r.track_id: r for r in out}
    assert by_id[1].backend_used == "hsemotion" and by_id[1].quality_ok is True
    assert by_id[2].backend_used == "emotic_context" and by_id[2].quality_ok is True
    assert by_id[1].aggression_score > 0.5
    assert by_id[2].distress_score > 0.5


def test_paper2_lucas_kanade_and_mcov_dimensions() -> None:
    g0 = np.zeros((60, 80), dtype=np.uint8)
    g1 = np.zeros((60, 80), dtype=np.uint8)
    u, v = compute_weighted_lucas_kanade(g0, g1)
    assert u.shape == (60, 80) and v.shape == (60, 80)

    for mode, expected_cols, expected_cov_dim in [("F1", 4, 10), ("F2", 8, 36), ("F3", 14, 105)]:
        samp = extract_roi_feature_samples(u, v, fg_mask=None, mode=mode)
        assert samp.shape[1] == expected_cols
        cov = _mcov_vector_from_features(samp)
        assert cov.shape == (expected_cov_dim,)

"""Deterministic feature-dimension and mathematical contract checks for Paper 1 & Paper 2 pipelines."""

from __future__ import annotations

import numpy as np

from src.modules.expression.features import build_gabor_bank, extract_gabor_features, extract_haar_la_features
from src.modules.movement.mcov import _mcov_vector_from_features, compute_weighted_lucas_kanade, extract_roi_feature_samples


def test_paper1_wavelet_and_gabor_feature_shapes() -> None:
    arr = np.zeros((64, 64), dtype=np.float32)
    haar_vec = extract_haar_la_features(arr, levels=2)
    assert haar_vec.shape == (16 * 16,)

    kernels = build_gabor_bank(scales=4, orientations=5)
    assert len(kernels) == 20
    gabor_vec = extract_gabor_features(arr, kernels, pool_size=(8, 8))
    assert gabor_vec.shape == (20 * 64,)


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

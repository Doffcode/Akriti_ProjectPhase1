"""Calibrated temporal clip-level meta-gate (Blend: LogReg + SVM-RBF + ExtraTrees + GradBoost).

Increases end-to-end threat classification accuracy and slashes false alarms without modifying
any standalone module weights (weapon YOLOv8m mAP@50 = 86.28% stays untouched).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.core.config import PROJECT_ROOT


class ClipMetaGate:
    """Scores clip/window temporal feature dicts using the saved cross-validated Blend meta-gate."""

    def __init__(self, weights_path: str | Path = "weights/fusion_meta_gate.joblib") -> None:
        p = Path(weights_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        bundle = joblib.load(p)
        self.model_name: str = bundle["model_name"]
        self.models: dict[str, Any] = bundle["models"]
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.oof_roc_auc: float = float(bundle.get("oof_roc_auc", 0.0))
        self.operating_points: dict[str, dict[str, Any]] = dict(bundle.get("operating_points", {}))

    def predict_proba(self, features: dict[str, float]) -> float:
        x = np.array([[float(features.get(k, 0.0)) for k in self.feature_names]], dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        probs = [float(m.predict_proba(x)[0, 1]) for m in self.models.values()]
        return float(np.mean(probs))

    def threshold_for(self, mode: str = "zero_fn") -> float:
        if mode not in self.operating_points:
            raise KeyError(f"Unknown mode '{mode}'. Choose from {sorted(self.operating_points)}")
        return float(self.operating_points[mode]["threshold"])

    def classify(self, features: dict[str, float], mode: str = "zero_fn") -> tuple[bool, float, float]:
        prob = self.predict_proba(features)
        th = self.threshold_for(mode)
        return prob >= th, prob, th

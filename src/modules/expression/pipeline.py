"""Complete Paper 1 pipeline: HWT(LA) + Gabor(4x5) -> NLPCA -> Weighted Fusion -> RBF-SVM."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import build_gabor_bank, extract_gabor_features, extract_haar_la_features, preprocess_face
from .nlpca import NLPCAReducer


class Paper1EmotionPipeline:
    """Implements Reddy et al. (2019) NLPCA-SVM with Weighted Fusion."""

    def __init__(
        self,
        emotions: list[str] | None = None,
        gabor_scales: int = 4,
        gabor_orientations: int = 5,
        compression_ratio: int = 20,
        fusion_mode: str = "weighted",
        device: str = "cpu",
    ) -> None:
        self.emotions = emotions or ["anger", "disgust", "fear", "joy", "sad", "surprise"]
        self.gabor_scales = gabor_scales
        self.gabor_orientations = gabor_orientations
        self.compression_ratio = compression_ratio
        self.fusion_mode = fusion_mode
        self.device = device

        self._kernels = build_gabor_bank(scales=gabor_scales, orientations=gabor_orientations)
        self._reducer_global = NLPCAReducer(compression_ratio=compression_ratio, device=device)
        self._reducer_local = NLPCAReducer(compression_ratio=compression_ratio, device=device)
        self._scaler_global = StandardScaler()
        self._scaler_local = StandardScaler()
        self._weights_global: np.ndarray | None = None
        self._weights_local: np.ndarray | None = None
        self._svm = SVC(kernel="rbf", probability=True, C=3.0, gamma="scale", class_weight="balanced")
        self.is_fitted = False

    def _extract_raw_pair(self, face_imgs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        g_feats: list[np.ndarray] = []
        l_feats: list[np.ndarray] = []
        for img in face_imgs:
            norm = preprocess_face(img)
            g_feats.append(extract_haar_la_features(norm))
            l_feats.append(extract_gabor_features(norm, self._kernels))
        return np.vstack(g_feats), np.vstack(l_feats)

    @staticmethod
    def _variance_weights(X: np.ndarray) -> np.ndarray:
        """Feature ranking weights computed from variance relative to the feature-set mean (Section 6.2)."""
        var = np.var(X, axis=0)
        total = float(np.sum(var))
        if total <= 1e-12:
            return np.ones(X.shape[1], dtype=np.float32) / max(1, X.shape[1])
        return (var / total).astype(np.float32)

    def _fuse(self, Z_global: np.ndarray, Z_local: np.ndarray) -> np.ndarray:
        if self.fusion_mode == "concatenated":
            return np.hstack([Z_global, Z_local])
        assert self._weights_global is not None and self._weights_local is not None
        return np.hstack([Z_global * self._weights_global, Z_local * self._weights_local])

    def fit(self, face_imgs: list[np.ndarray], labels: list[str]) -> Paper1EmotionPipeline:
        X_g, X_l = self._extract_raw_pair(face_imgs)
        Z_g = self._scaler_global.fit_transform(self._reducer_global.fit_transform(X_g))
        Z_l = self._scaler_local.fit_transform(self._reducer_local.fit_transform(X_l))
        self._weights_global = self._variance_weights(Z_g)
        self._weights_local = self._variance_weights(Z_l)
        fused = self._fuse(Z_g, Z_l)
        self._svm.fit(fused, labels)
        self.is_fitted = True
        return self

    def predict_proba(self, face_img: np.ndarray) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("Paper1EmotionPipeline is not fitted yet.")
        X_g, X_l = self._extract_raw_pair([face_img])
        Z_g = self._scaler_global.transform(self._reducer_global.transform(X_g))
        Z_l = self._scaler_local.transform(self._reducer_local.transform(X_l))
        fused = self._fuse(Z_g, Z_l)
        probs = self._svm.predict_proba(fused)[0]
        classes = list(self._svm.classes_)
        score_map = {emo: 0.0 for emo in self.emotions}
        for cls_name, p in zip(classes, probs):
            score_map[str(cls_name)] = float(p)
        return score_map

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        orig_dev_g = self._reducer_global.device
        orig_dev_l = self._reducer_local.device
        self._reducer_global.to("cpu")
        self._reducer_local.to("cpu")
        payload: dict[str, Any] = {
            "emotions": self.emotions,
            "gabor_scales": self.gabor_scales,
            "gabor_orientations": self.gabor_orientations,
            "compression_ratio": self.compression_ratio,
            "fusion_mode": self.fusion_mode,
            "reducer_global": self._reducer_global,
            "reducer_local": self._reducer_local,
            "scaler_global": self._scaler_global,
            "scaler_local": self._scaler_local,
            "weights_global": self._weights_global,
            "weights_local": self._weights_local,
            "svm": self._svm,
        }
        try:
            joblib.dump(payload, out)
        finally:
            self._reducer_global.to(orig_dev_g)
            self._reducer_local.to(orig_dev_l)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> Paper1EmotionPipeline:
        orig_loader = getattr(torch.storage, "_load_from_bytes", None)
        if orig_loader is not None:
            torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        try:
            payload = joblib.load(path)
        finally:
            if orig_loader is not None:
                torch.storage._load_from_bytes = orig_loader
        obj = cls(
            emotions=payload["emotions"],
            gabor_scales=payload["gabor_scales"],
            gabor_orientations=payload["gabor_orientations"],
            compression_ratio=payload["compression_ratio"],
            fusion_mode=payload["fusion_mode"],
            device=device,
        )
        obj._reducer_global = payload["reducer_global"].to(device)
        obj._reducer_local = payload["reducer_local"].to(device)
        obj._scaler_global = payload["scaler_global"]
        obj._scaler_local = payload["scaler_local"]
        obj._weights_global = payload["weights_global"]
        obj._weights_local = payload["weights_local"]
        obj._svm = payload["svm"]
        obj.is_fitted = True
        return obj

"""Primary Module 2 backend: HSEmotion / EmotiEffLib (Savchenko, 2021).

Replaces handcrafted Haar/Gabor + NLPCA-SVM with lightweight EfficientNet models
pretrained on VGGFace2 and fine-tuned strictly on real in-the-wild AffectNet faces
(selected on real VGAF/AFEW video benchmarks). Zero synthetic data is used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np

# Map EmotiEffLib class strings to canonical project emotion keys.
_LABEL_MAP: dict[str, str] = {
    "anger": "anger",
    "angry": "anger",
    "contempt": "contempt",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "joy",
    "happy": "joy",
    "joy": "joy",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
}

CANONICAL_EMOTIONS_8 = ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sad", "surprise"]
CANONICAL_EMOTIONS_6 = ["anger", "disgust", "fear", "joy", "sad", "surprise"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    exp = np.exp(x)
    denom = float(np.sum(exp))
    if denom <= 0.0:
        return np.full_like(x, 1.0 / max(1, len(x)))
    return exp / denom


class HSEmotionBackend:
    """Wrapper over EmotiEffLib (HSEmotion) supporting ONNX/PyTorch + optional linear probe."""

    def __init__(
        self,
        model_name: str = "enet_b0_8_best_vgaf",
        engine: str = "onnx",
        device: str = "cpu",
        calibration_path: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.engine = engine
        self.device = device
        self.calibration_path = Path(calibration_path) if calibration_path else None

        self._recognizer: Any = None
        self._idx_to_label: dict[int, str] = {}
        self._probe: dict[str, Any] | None = None

        self._load_recognizer()
        if self.calibration_path and self.calibration_path.exists():
            self._probe = joblib.load(self.calibration_path)

    def _load_recognizer(self) -> None:
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer

        kwargs: dict[str, Any] = {"engine": self.engine, "model_name": self.model_name}
        if self.engine == "torch":
            kwargs["device"] = self.device
        self._recognizer = EmotiEffLibRecognizer(**kwargs)
        raw_map = getattr(self._recognizer, "idx_to_emotion_class", {})
        self._idx_to_label = {
            int(k): _LABEL_MAP.get(str(v).strip().lower(), str(v).strip().lower())
            for k, v in raw_map.items()
        }

    @property
    def labels(self) -> list[str]:
        if self._probe is not None and "classes" in self._probe:
            return list(self._probe["classes"])
        return [self._idx_to_label[i] for i in sorted(self._idx_to_label)]

    @property
    def has_calibration_probe(self) -> bool:
        return self._probe is not None

    def extract_embedding(self, face_bgr: np.ndarray) -> np.ndarray:
        """Return dense visual embedding from the HSEmotion backbone for an RGB face crop."""
        if face_bgr.size == 0:
            raise ValueError("Empty face crop passed to HSEmotionBackend.extract_embedding.")
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB) if face_bgr.ndim == 3 else cv2.cvtColor(face_bgr, cv2.COLOR_GRAY2RGB)
        feat = self._recognizer.extract_features(rgb)
        return np.asarray(feat, dtype=np.float32).reshape(-1)

    def predict_proba(self, face_bgr: np.ndarray) -> dict[str, float]:
        """Predict calibrated emotion probabilities over canonical lowercase emotion labels."""
        if face_bgr.size == 0:
            return {}
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB) if face_bgr.ndim == 3 else cv2.cvtColor(face_bgr, cv2.COLOR_GRAY2RGB)

        if self._probe is not None:
            feat = np.asarray(self._recognizer.extract_features(rgb), dtype=np.float32).reshape(1, -1)
            scaler = self._probe.get("scaler")
            clf = self._probe["classifier"]
            classes = list(self._probe["classes"])
            if scaler is not None:
                feat = scaler.transform(feat)
            probs = clf.predict_proba(feat)[0]
            return {cls: float(p) for cls, p in zip(classes, probs)}

        _, raw_scores = self._recognizer.predict_emotions(rgb, logits=True)
        probs = _softmax(np.asarray(raw_scores, dtype=np.float64).reshape(-1))
        out: dict[str, float] = {}
        for idx, p in enumerate(probs):
            lbl = self._idx_to_label.get(idx, f"class_{idx}")
            out[lbl] = float(p)
        return out

    def predict_batch_embeddings(self, faces_bgr: list[np.ndarray]) -> np.ndarray:
        """Extract embeddings for a list of BGR face images."""
        feats = [self.extract_embedding(im) for im in faces_bgr]
        return np.vstack(feats)

    @staticmethod
    def compute_risk_scores(scores: dict[str, float]) -> tuple[float, float]:
        """Map emotion probabilities onto continuous aggression and distress risk scores."""
        aggression = min(
            1.0,
            0.70 * scores.get("anger", 0.0)
            + 0.20 * scores.get("disgust", 0.0)
            + 0.10 * scores.get("contempt", 0.0),
        )
        distress = min(
            1.0,
            0.85 * scores.get("fear", 0.0) + 0.15 * scores.get("sad", 0.0),
        )
        return float(aggression), float(distress)

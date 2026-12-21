"""EMOTIC body + scene context fallback backend (Kosti et al., 2020, IEEE TPAMI).

Activated whenever the face quality gate rejects a CCTV person crop (blurry, tiny,
or turned away from the camera). Uses a dual-stream ResNet-18 architecture fusing:
  1. Body stream: tight person bounding-box crop from TrackedPerson.bbox
  2. Scene stream: full CCTV frame context
Outputs 26 multi-label discrete emotion probabilities plus continuous
Valence, Arousal, and Dominance (VAD) predictions normalized to [0, 1].
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from src.core.schemas import BBox

# Official EMOTIC 26 discrete emotion categories (alphabetical order).
EMOTIC_CATEGORIES: list[str] = [
    "Affection",
    "Anger",
    "Annoyance",
    "Anticipation",
    "Aversion",
    "Confidence",
    "Disapproval",
    "Disconnection",
    "Disquietment",
    "Doubt/Confusion",
    "Embarrassment",
    "Engagement",
    "Esteem",
    "Excitement",
    "Fatigue",
    "Fear",
    "Happiness",
    "Pain",
    "Peace",
    "Pleasure",
    "Sadness",
    "Sensitivity",
    "Suffering",
    "Surprise",
    "Sympathy",
    "Yearning",
]

EMOTIC_CAT_TO_IDX = {name: i for i, name in enumerate(EMOTIC_CATEGORIES)}

# Categories signaling aggression/threat intent or victim distress.
AGGRESSION_CATS = {"Anger": 0.50, "Annoyance": 0.25, "Disapproval": 0.15, "Aversion": 0.10}
DISTRESS_CATS = {"Fear": 0.40, "Suffering": 0.20, "Pain": 0.20, "Sadness": 0.12, "Disquietment": 0.08}

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def build_emotic_transforms(img_size: int = 224, train: bool = False) -> transforms.Compose:
    """Create standard ImageNet normalization transforms for real EMOTIC body/scene crops."""
    if train:
        return transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


class EmoticDualStreamNet(nn.Module):
    """Dual-stream ResNet-18 fusing person body crop + full scene context (Kosti et al., 2020)."""

    def __init__(self, num_classes: int = 26, pretrained: bool = True, dropout: float = 0.4) -> None:
        super().__init__()
        body_weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        ctx_weights = models.ResNet18_Weights.DEFAULT if pretrained else None

        body_net = models.resnet18(weights=body_weights)
        ctx_net = models.resnet18(weights=ctx_weights)

        body_dim = body_net.fc.in_features
        ctx_dim = ctx_net.fc.in_features
        body_net.fc = nn.Identity()
        ctx_net.fc = nn.Identity()

        self.body_encoder = body_net
        self.context_encoder = ctx_net

        self.fusion = nn.Sequential(
            nn.Linear(body_dim + ctx_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.cat_head = nn.Linear(256, num_classes)
        self.vad_head = nn.Sequential(nn.Linear(256, 3), nn.Sigmoid())

    def forward(self, body: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fb = self.body_encoder(body)
        fc = self.context_encoder(context)
        fused = self.fusion(torch.cat([fb, fc], dim=1))
        cat_logits = self.cat_head(fused)
        vad_pred = self.vad_head(fused)  # [valence, arousal, dominance] in [0, 1]
        return cat_logits, vad_pred


def map_emotic_to_canonical(
    cat_probs: dict[str, float],
    vad: tuple[float, float, float] | None = None,
    score_scale: float = 0.85,
) -> tuple[dict[str, float], float, float, str]:
    """Map 26 EMOTIC category probabilities + VAD onto canonical Module 2 scores.

    Returns (canonical_scores, aggression_score, distress_score, top_emotion).
    """
    raw_agg = sum(w * cat_probs.get(cat, 0.0) for cat, w in AGGRESSION_CATS.items())
    raw_dist = sum(w * cat_probs.get(cat, 0.0) for cat, w in DISTRESS_CATS.items())

    # Modulate gently with continuous Arousal/Valence/Dominance when available.
    if vad is not None:
        val, aro, dom = vad
        # High arousal + low valence strengthens negative affect confidence slightly.
        neg_intensity = max(0.0, (1.0 - val) * aro)
        raw_agg = min(1.0, raw_agg + 0.22 * neg_intensity * dom)
        raw_dist = min(1.0, raw_dist + 0.20 * neg_intensity * (1.0 - dom))

    aggression = float(min(1.0, max(0.0, raw_agg * score_scale)))
    distress = float(min(1.0, max(0.0, raw_dist * score_scale)))

    # Compact canonical dict for UI/visualization parity with HSEmotion.
    canonical = {
        "anger": round(float(cat_probs.get("Anger", 0.0) * 0.7 + cat_probs.get("Annoyance", 0.0) * 0.3), 4),
        "disgust": round(float(cat_probs.get("Aversion", 0.0) * 0.6 + cat_probs.get("Disapproval", 0.0) * 0.4), 4),
        "fear": round(float(cat_probs.get("Fear", 0.0) * 0.7 + cat_probs.get("Disquietment", 0.0) * 0.3), 4),
        "joy": round(float(max(cat_probs.get("Happiness", 0.0), cat_probs.get("Pleasure", 0.0))), 4),
        "sad": round(float(max(cat_probs.get("Sadness", 0.0), cat_probs.get("Suffering", 0.0))), 4),
        "surprise": round(float(cat_probs.get("Surprise", 0.0)), 4),
        "neutral": round(float(cat_probs.get("Peace", 0.0)), 4),
    }
    top_emo = max(cat_probs.items(), key=lambda kv: kv[1])[0].lower() if cat_probs else "unknown"
    return canonical, aggression, distress, top_emo


class EmoticContextFallback:
    """Inference wrapper for the trained dual-stream EMOTIC body+scene context model."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cpu",
        img_size: int = 224,
        score_scale: float = 0.85,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.img_size = int(img_size)
        self.score_scale = float(score_scale)
        self.transform = build_emotic_transforms(img_size=self.img_size, train=False)

        ckpt: dict[str, Any] = torch.load(self.weights_path, map_location=self.device, weights_only=False)
        self.categories: list[str] = list(ckpt.get("categories", EMOTIC_CATEGORIES))
        self.model = EmoticDualStreamNet(num_classes=len(self.categories), pretrained=False, dropout=0.0)
        state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt["model_state_dict"].items()}
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray, person_bbox: BBox) -> tuple[dict[str, float], float, float, str, dict[str, float]]:
        """Predict emotion context from full CCTV frame and tracked person bounding box.

        Returns (canonical_scores, aggression_score, distress_score, top_emotion, vad_dict).
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = person_bbox.as_int_tuple()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return {}, 0.0, 0.0, "unknown", {}

        body_bgr = frame_bgr[y1:y2, x1:x2]
        body_rgb = cv2.cvtColor(body_bgr, cv2.COLOR_BGR2RGB)
        ctx_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        body_t = self.transform(body_rgb).unsqueeze(0).to(self.device)
        ctx_t = self.transform(ctx_rgb).unsqueeze(0).to(self.device)

        cat_logits, vad_pred = self.model(body_t, ctx_t)
        probs_np = torch.sigmoid(cat_logits).squeeze(0).cpu().numpy()
        vad_np = vad_pred.squeeze(0).cpu().numpy()

        cat_probs = {c: float(p) for c, p in zip(self.categories, probs_np)}
        vad_tuple = (float(vad_np[0]), float(vad_np[1]), float(vad_np[2]))
        canonical, agg, dist, top_emo = map_emotic_to_canonical(
            cat_probs, vad=vad_tuple, score_scale=self.score_scale
        )
        vad_dict = {
            "valence": round(vad_tuple[0] * 9.0 + 1.0, 3),
            "arousal": round(vad_tuple[1] * 9.0 + 1.0, 3),
            "dominance": round(vad_tuple[2] * 9.0 + 1.0, 3),
        }
        return canonical, agg, dist, top_emo, vad_dict

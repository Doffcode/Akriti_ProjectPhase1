"""Standardized data contracts shared across all Akriti detection modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class WeaponState(str, Enum):
    WEAPON_PRESENT = "WEAPON_PRESENT"
    WEAPON_PARTIALLY_OCCLUDED = "WEAPON_PARTIALLY_OCCLUDED"
    WEAPON_IN_USE = "WEAPON_IN_USE"
    TEMPORARILY_OCCLUDED = "TEMPORARILY_OCCLUDED"
    SUSPECTED_CONCEALED_WEAPON = "SUSPECTED_CONCEALED_WEAPON"


class ThreatLevel(str, Enum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


# COCO 17-keypoint indices
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def iou(self, other: BBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (self.x1 - margin) <= x <= (self.x2 + margin) and (self.y1 - margin) <= y <= (self.y2 + margin)

    def expand(self, ratio: float, max_w: int, max_h: int) -> BBox:
        dx = self.width * ratio
        dy = self.height * ratio
        return BBox(
            x1=max(0.0, self.x1 - dx),
            y1=max(0.0, self.y1 - dy),
            x2=min(float(max_w), self.x2 + dx),
            y2=min(float(max_h), self.y2 + dy),
        )

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        return (int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2)))

    def to_list(self) -> list[float]:
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)]


@dataclass
class Keypoints:
    """Wrapper over (17, 3) COCO keypoints [x, y, conf]."""

    data: np.ndarray  # shape (17, 3)

    def point(self, idx: int, min_conf: float = 0.25) -> tuple[float, float] | None:
        if self.data is None or idx >= len(self.data):
            return None
        x, y, c = float(self.data[idx, 0]), float(self.data[idx, 1]), float(self.data[idx, 2])
        return (x, y) if c >= min_conf and (x > 0 or y > 0) else None

    def wrists(self, min_conf: float = 0.25) -> dict[str, tuple[float, float] | None]:
        return {
            "left": self.point(KP_LEFT_WRIST, min_conf),
            "right": self.point(KP_RIGHT_WRIST, min_conf),
        }

    def hips(self, min_conf: float = 0.25) -> dict[str, tuple[float, float] | None]:
        return {
            "left": self.point(KP_LEFT_HIP, min_conf),
            "right": self.point(KP_RIGHT_HIP, min_conf),
        }

    def shoulders(self, min_conf: float = 0.25) -> dict[str, tuple[float, float] | None]:
        return {
            "left": self.point(KP_LEFT_SHOULDER, min_conf),
            "right": self.point(KP_RIGHT_SHOULDER, min_conf),
        }


@dataclass
class TrackedPerson:
    track_id: int
    bbox: BBox
    conf: float
    keypoints: Keypoints | None = None
    face_bbox: BBox | None = None
    face_crop: np.ndarray | None = None
    face_quality_ok: bool = False


@dataclass
class FrameContext:
    frame_idx: int
    timestamp_sec: float
    frame_bgr: np.ndarray
    fps: float
    persons: list[TrackedPerson] = field(default_factory=list)


@dataclass
class WeaponDetection:
    label: str
    conf: float
    state: WeaponState
    bbox: BBox | None = None
    track_id: int | None = None
    is_partial: bool = False
    concealed_cues: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "conf": round(self.conf, 3),
            "state": self.state.value,
            "bbox": self.bbox.to_list() if self.bbox else None,
            "track_id": self.track_id,
            "is_partial": self.is_partial,
            "concealed_cues": self.concealed_cues,
            "reason": self.reason,
        }


@dataclass
class ExpressionResult:
    track_id: int
    emotion: str
    scores: dict[str, float]
    aggression_score: float
    distress_score: float
    quality_ok: bool
    backend_used: str = "nlpca_svm"

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "emotion": self.emotion,
            "scores": {k: round(v, 3) for k, v in self.scores.items()},
            "aggression_score": round(self.aggression_score, 3),
            "distress_score": round(self.distress_score, 3),
            "quality_ok": self.quality_ok,
            "backend_used": self.backend_used,
        }


@dataclass
class ViolenceEvent:
    track_ids: list[int]
    score: float
    kind: str  # "strike", "grappling", "fall", "lunge"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FollowingEvent:
    follower_id: int
    target_id: int
    duration_sec: float
    score: float
    distance_norm: float
    heading_alignment: float
    bystander_count: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MovementResult:
    mcov_global_score: float = 0.0
    mcov_abnormal: bool = False
    mcov_grid_scores: list[list[float]] = field(default_factory=list)
    person_violence_scores: dict[int, float] = field(default_factory=dict)
    violence_events: list[ViolenceEvent] = field(default_factory=list)
    following_events: list[FollowingEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mcov_global_score": round(self.mcov_global_score, 3),
            "mcov_abnormal": self.mcov_abnormal,
            "mcov_grid_scores": [[round(c, 3) for c in row] for row in self.mcov_grid_scores],
            "person_violence_scores": {k: round(v, 3) for k, v in self.person_violence_scores.items()},
            "violence_events": [e.to_dict() for e in self.violence_events],
            "following_events": [e.to_dict() for e in self.following_events],
        }


@dataclass
class IncidentEvent:
    event_id: str
    timestamp_sec: float
    frame_idx: int
    threat_level: ThreatLevel
    score: float
    track_ids: list[int]
    categories: list[str]
    reasons: list[str]
    snapshot_path: str | None = None
    clip_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "frame_idx": self.frame_idx,
            "threat_level": self.threat_level.value,
            "score": round(self.score, 3),
            "track_ids": self.track_ids,
            "categories": self.categories,
            "reasons": self.reasons,
            "snapshot_path": self.snapshot_path,
            "clip_path": self.clip_path,
        }


@dataclass
class PipelineResult:
    frame_idx: int
    timestamp_sec: float
    threat_level: ThreatLevel
    threat_score: float
    persons_count: int
    weapons: list[WeaponDetection] = field(default_factory=list)
    expressions: list[ExpressionResult] = field(default_factory=list)
    movement: MovementResult = field(default_factory=MovementResult)
    active_reasons: list[str] = field(default_factory=list)
    incident: IncidentEvent | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "threat_level": self.threat_level.value,
            "threat_score": round(self.threat_score, 3),
            "persons_count": self.persons_count,
            "weapons": [w.to_dict() for w in self.weapons],
            "expressions": [e.to_dict() for e in self.expressions],
            "movement": self.movement.to_dict(),
            "active_reasons": self.active_reasons,
            "incident": self.incident.to_dict() if self.incident else None,
        }

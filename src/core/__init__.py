"""Shared core primitives: configuration, schemas, video ingest, and person tracking/pose."""

from .config import load_config, resolve_device
from .schemas import (
    BBox,
    ExpressionResult,
    FollowingEvent,
    FrameContext,
    IncidentEvent,
    Keypoints,
    MovementResult,
    PipelineResult,
    ThreatLevel,
    TrackedPerson,
    ViolenceEvent,
    WeaponDetection,
    WeaponState,
)

__all__ = [
    "BBox",
    "ExpressionResult",
    "FollowingEvent",
    "FrameContext",
    "IncidentEvent",
    "Keypoints",
    "MovementResult",
    "PipelineResult",
    "ThreatLevel",
    "TrackedPerson",
    "ViolenceEvent",
    "WeaponDetection",
    "WeaponState",
    "load_config",
    "resolve_device",
]

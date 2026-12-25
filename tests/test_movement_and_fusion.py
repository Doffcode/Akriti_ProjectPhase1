"""Deterministic unit tests for Following trajectory logic, Pose Violence kinematics, and Threat Fusion."""

from __future__ import annotations

import numpy as np

from src.core.config import load_config
from src.core.schemas import (
    BBox,
    ExpressionResult,
    FrameContext,
    MovementResult,
    ThreatLevel,
    TrackedPerson,
    ViolenceEvent,
    WeaponDetection,
    WeaponState,
)
from src.fusion.engine import ThreatFusionEngine
from src.modules.movement.following import FollowingStalkingAnalyzer
from src.modules.movement.violence import PoseViolenceAnalyzer


def test_following_analyzer_flags_sustained_trailing() -> None:
    analyzer = FollowingStalkingAnalyzer(window_seconds=8.0, min_duration_seconds=3.0)
    dummy_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    events = []
    # Person 2 trails 150px behind Person 1 moving right at ~40px/sec for 5 seconds
    for step in range(26):
        ts = step * 0.2
        x_target = 250.0 + step * 8.0
        x_follower = x_target - 150.0
        ctx = FrameContext(
            frame_idx=step,
            timestamp_sec=ts,
            frame_bgr=dummy_frame,
            fps=5.0,
            persons=[
                TrackedPerson(track_id=1, bbox=BBox(x_target - 25, 100, x_target + 25, 220), conf=0.9),
                TrackedPerson(track_id=2, bbox=BBox(x_follower - 25, 100, x_follower + 25, 220), conf=0.9),
            ],
        )
        events = analyzer.analyze(ctx)
    assert len(events) == 1
    assert events[0].follower_id == 2 and events[0].target_id == 1
    assert events[0].duration_sec >= 3.0


def test_pose_violence_detects_sudden_fall() -> None:
    analyzer = PoseViolenceAnalyzer()
    dummy_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    events = []
    # Upright for 4 frames (width 40, height 120 -> AR=0.33), then collapsed (width 130, height 60 -> AR=2.16)
    for step in range(8):
        box = BBox(100, 100, 140, 220) if step < 4 else BBox(100, 160, 230, 220)
        ctx = FrameContext(
            frame_idx=step,
            timestamp_sec=step * 0.2,
            frame_bgr=dummy_frame,
            fps=5.0,
            persons=[TrackedPerson(track_id=5, bbox=box, conf=0.9)],
        )
        _, events = analyzer.analyze(ctx)
    assert any(e.kind == "fall" and 5 in e.track_ids for e in events)


def test_threat_fusion_escalation_and_cooldown() -> None:
    cfg = load_config()
    fusion = ThreatFusionEngine(cfg)

    # 1. Weapon IN USE -> CRITICAL
    lvl, score, _, inc = fusion.evaluate(
        frame_idx=1,
        timestamp_sec=1.0,
        weapons=[WeaponDetection(label="knife", conf=0.8, state=WeaponState.WEAPON_IN_USE, track_id=3, reason="knife in hand")],
        expressions=[],
        movement=MovementResult(),
    )
    assert lvl == ThreatLevel.CRITICAL and score >= 0.90
    assert inc is not None

    # 2. Within cooldown -> no duplicate IncidentEvent emitted
    lvl2, _, _, inc2 = fusion.evaluate(
        frame_idx=2,
        timestamp_sec=2.0,
        weapons=[WeaponDetection(label="knife", conf=0.8, state=WeaponState.WEAPON_IN_USE, track_id=3, reason="knife in hand")],
        expressions=[],
        movement=MovementResult(),
    )
    assert lvl2 == ThreatLevel.CRITICAL
    assert inc2 is None

    # 3. Past cooldown: Concealed suspect + facial aggression -> HIGH
    lvl3, score3, _, inc3 = fusion.evaluate(
        frame_idx=150,
        timestamp_sec=12.0,
        weapons=[WeaponDetection(label="concealed_suspect", conf=0.65, state=WeaponState.SUSPECTED_CONCEALED_WEAPON, track_id=4, reason="gait")],
        expressions=[ExpressionResult(track_id=4, emotion="anger", scores={"anger": 0.9}, aggression_score=0.82, distress_score=0.0, quality_ok=True)],
        movement=MovementResult(violence_events=[ViolenceEvent(track_ids=[4, 5], score=0.70, kind="lunge", reason="lunge")]),
    )
    assert lvl3 in (ThreatLevel.HIGH, ThreatLevel.CRITICAL) and score3 >= 0.72
    assert inc3 is not None


def test_fusion_persistence_dampens_single_frame_low_conf_weapon() -> None:
    cfg = load_config()
    fusion = ThreatFusionEngine(cfg)

    low_w = WeaponDetection(label="knife", conf=0.20, state=WeaponState.WEAPON_IN_USE, track_id=9, reason="low-conf roi")

    # Frame 1: single uncorroborated low-confidence weapon spike must NOT saturate to 0.94 CRITICAL
    lvl1, s1, _, inc1 = fusion.evaluate(
        frame_idx=1,
        timestamp_sec=1.0,
        weapons=[low_w],
        expressions=[],
        movement=MovementResult(mcov_global_score=0.20),
    )
    assert lvl1 != ThreatLevel.CRITICAL and s1 <= 0.65
    assert inc1 is None

    # Frame 2: consecutive persistent WEAPON_IN_USE escalates to CRITICAL and logs IncidentEvent
    lvl2, s2, _, inc2 = fusion.evaluate(
        frame_idx=2,
        timestamp_sec=1.1,
        weapons=[low_w],
        expressions=[],
        movement=MovementResult(mcov_global_score=0.20),
    )
    assert lvl2 == ThreatLevel.CRITICAL and s2 >= 0.90
    assert inc2 is not None

    # After reset, single low-conf weapon WITH motion corroboration escalates immediately
    fusion.reset()
    lvl3, s3, _, inc3 = fusion.evaluate(
        frame_idx=10,
        timestamp_sec=10.0,
        weapons=[low_w],
        expressions=[],
        movement=MovementResult(mcov_global_score=0.72),
    )
    assert lvl3 == ThreatLevel.CRITICAL and s3 >= 0.90
    assert inc3 is not None


def test_clip_meta_gate_separates_calm_vs_violent_features() -> None:
    import json
    from pathlib import Path
    from src.fusion.meta_gate import ClipMetaGate

    gate_path = Path("weights/fusion_meta_gate.joblib")
    feat_path = Path("outputs/combined_rich_features.json")
    if not gate_path.exists() or not feat_path.exists():
        return

    gate = ClipMetaGate(gate_path)
    clips = json.loads(feat_path.read_text(encoding="utf-8"))["clips"]
    calm = next(c["features"] for c in clips if c["label"] == 0 and c["features"]["mcov_max"] < 0.2)
    fight = next(c["features"] for c in clips if c["label"] == 1 and c["features"]["mcov_max"] > 0.9 and c["features"]["viol_frames"] >= 10)

    is_t_calm, p_calm, th = gate.classify(calm, mode="zero_fn")
    is_t_fight, p_fight, _ = gate.classify(fight, mode="zero_fn")
    assert 0.0 <= p_calm <= 1.0 and 0.0 <= p_fight <= 1.0
    assert p_fight > p_calm
    assert is_t_fight is True
    assert is_t_calm is False or p_calm < th + 0.15

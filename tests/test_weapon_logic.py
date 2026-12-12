"""Deterministic unit tests for Indian weapon label normalization, ROI NMS, and concealed-carry cues."""

from __future__ import annotations

import math

import numpy as np

from src.core.schemas import KP_LEFT_HIP, KP_LEFT_WRIST, KP_RIGHT_HIP, KP_RIGHT_WRIST, BBox, Keypoints, TrackedPerson
from src.modules.weapon.concealed import ConcealedWeaponCueAnalyzer
from src.modules.weapon.detector import associate_weapon_to_person, deduplicate_weapon_boxes, normalize_weapon_label


def test_indian_weapon_label_normalization() -> None:
    assert normalize_weapon_label("lathi") == "blunt_object"
    assert normalize_weapon_label("iron_rod") == "blunt_object"
    assert normalize_weapon_label("Pistol") == "gun"
    assert normalize_weapon_label("machete") == "knife"
    assert normalize_weapon_label("cell phone") is None


def test_deduplicate_weapon_boxes_keeps_higher_conf() -> None:
    cands = [
        ("knife", 0.31, BBox(10, 10, 40, 40), True),
        ("knife", 0.78, BBox(11, 11, 41, 41), False),
        ("blunt_object", 0.65, BBox(100, 100, 160, 220), False),
    ]
    kept = deduplicate_weapon_boxes(cands, iou_thresh=0.45)
    assert len(kept) == 2
    assert kept[0][1] == 0.78


def test_associate_weapon_to_nearest_wrist() -> None:
    arr = np.zeros((17, 3), dtype=np.float32)
    arr[KP_RIGHT_WRIST] = [140.0, 160.0, 0.9]
    arr[KP_LEFT_WRIST] = [80.0, 160.0, 0.9]
    person = TrackedPerson(track_id=7, bbox=BBox(60, 50, 160, 250), conf=0.95, keypoints=Keypoints(arr))
    owner, side, _ = associate_weapon_to_person(BBox(135, 155, 175, 195), [person], wrist_link_ratio=0.45)
    assert owner is not None and owner.track_id == 7
    assert side == "right"


def test_concealed_carry_gait_asymmetry_vs_normal_walking() -> None:
    # Asymmetric walker: left arm swings, right arm stays pinned at hip
    asym = ConcealedWeaponCueAnalyzer(history_window=30, gait_asymmetry_ratio=2.4, min_walking_hip_disp=0.15, waist_reach_frames=8)
    flagged_asym = False
    for t in range(25):
        cx = 100.0 + t * 4.0
        arr = np.zeros((17, 3), dtype=np.float32)
        arr[KP_LEFT_HIP] = [cx - 10, 200.0, 0.9]
        arr[KP_RIGHT_HIP] = [cx + 10, 200.0, 0.9]
        arr[KP_LEFT_WRIST] = [cx - 18 + 30.0 * math.sin(t * 0.6), 200.0, 0.9]
        arr[KP_RIGHT_WRIST] = [cx + 10, 201.0, 0.9]  # pinned near hip
        p = TrackedPerson(track_id=1, bbox=BBox(cx - 30, 100, cx + 30, 300), conf=0.9, keypoints=Keypoints(arr))
        flagged, _, cues = asym.update_and_check(p)
        if flagged:
            flagged_asym = True
            assert "arm_swing_asymmetry_pinned_hip" in cues
    assert flagged_asym is True

    # Normal walker: both arms swing symmetrically -> should NOT trigger
    sym = ConcealedWeaponCueAnalyzer(history_window=30, gait_asymmetry_ratio=2.4, min_walking_hip_disp=0.15, waist_reach_frames=8)
    flagged_sym = False
    for t in range(25):
        cx = 100.0 + t * 4.0
        arr = np.zeros((17, 3), dtype=np.float32)
        arr[KP_LEFT_HIP] = [cx - 10, 200.0, 0.9]
        arr[KP_RIGHT_HIP] = [cx + 10, 200.0, 0.9]
        arr[KP_LEFT_WRIST] = [cx - 18 + 25.0 * math.sin(t * 0.6), 195.0, 0.9]
        arr[KP_RIGHT_WRIST] = [cx + 18 - 25.0 * math.sin(t * 0.6), 195.0, 0.9]
        p = TrackedPerson(track_id=2, bbox=BBox(cx - 30, 100, cx + 30, 300), conf=0.9, keypoints=Keypoints(arr))
        flagged, _, _ = sym.update_and_check(p)
        flagged_sym = flagged_sym or flagged
    assert flagged_sym is False

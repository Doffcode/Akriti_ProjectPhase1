"""Deterministic unit tests for shared config, bounding boxes, and keypoints."""

from __future__ import annotations

import numpy as np

from src.core.config import load_config
from src.core.schemas import KP_LEFT_WRIST, KP_RIGHT_WRIST, BBox, Keypoints


def test_load_default_config_with_overrides() -> None:
    cfg = load_config(overrides={"modules": {"weapon": {"enabled": False}}})
    assert cfg["modules"]["weapon"]["enabled"] is False
    assert cfg["modules"]["expression"]["enabled"] is True
    assert cfg["modules"]["weapon"]["classes"] == ["gun", "knife", "blunt_object"]


def test_bbox_iou_and_expand() -> None:
    a = BBox(10, 10, 50, 50)
    b = BBox(30, 30, 70, 70)
    assert round(a.iou(b), 4) == round(400 / (1600 + 1600 - 400), 4)
    exp = a.expand(0.5, max_w=100, max_h=100)
    assert exp.x1 == 0.0 and exp.y1 == 0.0 and exp.x2 == 70.0 and exp.y2 == 70.0


def test_keypoints_wrists_confidence_filter() -> None:
    arr = np.zeros((17, 3), dtype=np.float32)
    arr[KP_LEFT_WRIST] = [100.0, 200.0, 0.9]
    arr[KP_RIGHT_WRIST] = [140.0, 200.0, 0.1]  # below min_conf
    kps = Keypoints(arr)
    wrists = kps.wrists(min_conf=0.25)
    assert wrists["left"] == (100.0, 200.0)
    assert wrists["right"] is None

"""Biomechanical gait & waistband-reach cues for flagging suspected concealed weapons in RGB CCTV."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from src.core.schemas import (
    KP_LEFT_HIP,
    KP_LEFT_WRIST,
    KP_RIGHT_HIP,
    KP_RIGHT_WRIST,
    TrackedPerson,
)


@dataclass
class _PersonGaitHistory:
    hip_centers: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))
    left_wrist_rel: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))
    right_wrist_rel: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))
    waist_reach_count: int = 0
    last_body_height: float = 100.0


class ConcealedWeaponCueAnalyzer:
    """Flags suspected concealed carry via skeletal arm-swing asymmetry & waistband reach cues."""

    def __init__(
        self,
        history_window: int = 45,
        gait_asymmetry_ratio: float = 2.4,
        min_walking_hip_disp: float = 0.15,
        waist_reach_frames: int = 10,
    ) -> None:
        self.history_window = max(12, history_window)
        self.gait_asymmetry_ratio = gait_asymmetry_ratio
        self.min_walking_hip_disp = min_walking_hip_disp
        self.waist_reach_frames = waist_reach_frames
        self._histories: dict[int, _PersonGaitHistory] = {}

    def reset(self) -> None:
        self._histories.clear()

    def update_and_check(self, person: TrackedPerson) -> tuple[bool, float, list[str]]:
        """Update skeletal history for one person and return (flagged, confidence, cues)."""
        if person.keypoints is None or person.bbox.height <= 1.0:
            return False, 0.0, []

        hist = self._histories.get(person.track_id)
        if hist is None:
            hist = _PersonGaitHistory(
                hip_centers=deque(maxlen=self.history_window),
                left_wrist_rel=deque(maxlen=self.history_window),
                right_wrist_rel=deque(maxlen=self.history_window),
            )
            self._histories[person.track_id] = hist

        bh = person.bbox.height
        hist.last_body_height = bh

        lh = person.keypoints.point(KP_LEFT_HIP, 0.25)
        rh = person.keypoints.point(KP_RIGHT_HIP, 0.25)
        if lh and rh:
            hip_cx, hip_cy = (lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5
        elif lh or rh:
            hip_cx, hip_cy = lh or rh  # type: ignore[misc]
        else:
            hip_cx, hip_cy = person.bbox.center

        hist.hip_centers.append((hip_cx / bh, hip_cy / bh))

        lw = person.keypoints.point(KP_LEFT_WRIST, 0.25)
        rw = person.keypoints.point(KP_RIGHT_WRIST, 0.25)
        near_waist = False

        if lw is not None:
            rel_lx, rel_ly = (lw[0] - hip_cx) / bh, (lw[1] - hip_cy) / bh
            hist.left_wrist_rel.append((rel_lx, rel_ly))
            if math.hypot(rel_lx, rel_ly) < 0.16:
                near_waist = True
        if rw is not None:
            rel_rx, rel_ry = (rw[0] - hip_cx) / bh, (rw[1] - hip_cy) / bh
            hist.right_wrist_rel.append((rel_rx, rel_ry))
            if math.hypot(rel_rx, rel_ry) < 0.16:
                near_waist = True

        hist.waist_reach_count = hist.waist_reach_count + 1 if near_waist else max(0, hist.waist_reach_count - 1)

        if len(hist.hip_centers) < max(10, self.history_window // 3):
            return False, 0.0, []

        hx0, hy0 = hist.hip_centers[0]
        hx1, hy1 = hist.hip_centers[-1]
        hip_disp = math.hypot(hx1 - hx0, hy1 - hy0)
        is_walking = hip_disp >= self.min_walking_hip_disp

        cues: list[str] = []
        asym_score = 0.0
        if is_walking and len(hist.left_wrist_rel) >= 8 and len(hist.right_wrist_rel) >= 8:
            l_amp = _motion_amplitude(hist.left_wrist_rel)
            r_amp = _motion_amplitude(hist.right_wrist_rel)
            low_amp, high_amp = min(l_amp, r_amp), max(l_amp, r_amp)
            if high_amp > 0.06 and (low_amp < 0.025 or high_amp / max(low_amp, 1e-4) >= self.gait_asymmetry_ratio):
                # Also verify the restricted wrist remains near the waist/hip
                pinned_dist = _mean_dist(hist.left_wrist_rel if l_amp <= r_amp else hist.right_wrist_rel)
                if pinned_dist < 0.24:
                    cues.append("arm_swing_asymmetry_pinned_hip")
                    asym_score = min(1.0, (high_amp / max(low_amp, 0.01)) / 4.0)

        waist_score = 0.0
        if hist.waist_reach_count >= self.waist_reach_frames and is_walking:
            cues.append("sustained_waistband_reach")
            waist_score = min(1.0, hist.waist_reach_count / (self.waist_reach_frames * 1.5))

        if len(cues) >= 2 or (asym_score >= 0.75 and near_waist):
            conf = round(min(0.85, 0.45 + 0.25 * asym_score + 0.20 * waist_score), 3)
            return True, conf, cues
        return False, 0.0, []


def _motion_amplitude(pts: deque[tuple[float, float]]) -> float:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def _mean_dist(pts: deque[tuple[float, float]]) -> float:
    return sum(math.hypot(p[0], p[1]) for p in pts) / max(1, len(pts))

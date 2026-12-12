"""Person-level pose & interaction kinematics for detecting violent / harm-intended actions."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from src.core.schemas import (
    KP_LEFT_ANKLE,
    KP_LEFT_WRIST,
    KP_RIGHT_ANKLE,
    KP_RIGHT_WRIST,
    FrameContext,
    ViolenceEvent,
)


@dataclass
class _KinematicsHistory:
    centers: deque[tuple[float, float, float, float]] = field(default_factory=lambda: deque(maxlen=15))  # (x, y, bh, ts)
    wrists: deque[tuple[tuple[float, float] | None, tuple[float, float] | None, float]] = field(
        default_factory=lambda: deque(maxlen=8)
    )
    ankles: deque[tuple[tuple[float, float] | None, tuple[float, float] | None, float]] = field(
        default_factory=lambda: deque(maxlen=8)
    )
    aspect_ratios: deque[float] = field(default_factory=lambda: deque(maxlen=12))


class PoseViolenceAnalyzer:
    """Detects strikes, close-range grappling/lunges, and sudden falls from pose tracks."""

    def __init__(
        self,
        wrist_strike_speed_norm: float = 1.65,
        approach_closing_speed_norm: float = 0.90,
        proximity_dist_ratio: float = 0.85,
        fall_aspect_ratio: float = 1.35,
        min_violence_score: float = 0.58,
    ) -> None:
        self.wrist_strike_speed_norm = wrist_strike_speed_norm
        self.approach_closing_speed_norm = approach_closing_speed_norm
        self.proximity_dist_ratio = proximity_dist_ratio
        self.fall_aspect_ratio = fall_aspect_ratio
        self.min_violence_score = min_violence_score
        self._histories: dict[int, _KinematicsHistory] = {}

    def reset(self) -> None:
        self._histories.clear()

    def _limb_speed(
        self,
        hist_buf: deque[tuple[tuple[float, float] | None, tuple[float, float] | None, float]],
        bh: float,
    ) -> float:
        if len(hist_buf) < 2:
            return 0.0
        l0, r0, t0 = hist_buf[-2]
        l1, r1, t1 = hist_buf[-1]
        dt = max(t1 - t0, 1e-3)
        speeds = []
        if l0 and l1:
            speeds.append((math.hypot(l1[0] - l0[0], l1[1] - l0[1]) / bh) / dt)
        if r0 and r1:
            speeds.append((math.hypot(r1[0] - r0[0], r1[1] - r0[1]) / bh) / dt)
        return max(speeds) if speeds else 0.0

    def analyze(self, ctx: FrameContext) -> tuple[dict[int, float], list[ViolenceEvent]]:
        person_scores: dict[int, float] = {}
        events: list[ViolenceEvent] = []
        ts = ctx.timestamp_sec

        for p in ctx.persons:
            hist = self._histories.setdefault(p.track_id, _KinematicsHistory())
            bh = max(p.bbox.height, 1.0)
            cx, cy = p.bbox.center
            hist.centers.append((cx, cy, bh, ts))
            hist.aspect_ratios.append(p.bbox.width / bh)

            lw = p.keypoints.point(KP_LEFT_WRIST, 0.20) if p.keypoints else None
            rw = p.keypoints.point(KP_RIGHT_WRIST, 0.20) if p.keypoints else None
            la = p.keypoints.point(KP_LEFT_ANKLE, 0.20) if p.keypoints else None
            ra = p.keypoints.point(KP_RIGHT_ANKLE, 0.20) if p.keypoints else None
            hist.wrists.append((lw, rw, ts))
            hist.ankles.append((la, ra, ts))

            wrist_spd = self._limb_speed(hist.wrists, bh)
            ankle_spd = self._limb_speed(hist.ankles, bh)
            limb_spd = max(wrist_spd, ankle_spd * 0.9)

            score = min(1.0, limb_spd / (self.wrist_strike_speed_norm * 1.4))

            # Sudden fall detection: previously upright (aspect < 0.75) -> now horizontal (> fall_aspect_ratio)
            if len(hist.aspect_ratios) >= 6:
                early_ar = sum(list(hist.aspect_ratios)[:3]) / 3.0
                recent_ar = sum(list(hist.aspect_ratios)[-3:]) / 3.0
                if early_ar < 0.78 and recent_ar >= self.fall_aspect_ratio:
                    fall_score = min(1.0, 0.65 + (recent_ar - self.fall_aspect_ratio) * 0.3)
                    score = max(score, fall_score)
                    events.append(
                        ViolenceEvent(
                            track_ids=[p.track_id],
                            score=fall_score,
                            kind="fall",
                            reason=f"Person #{p.track_id} sudden posture collapse (AR {early_ar:.2f}->{recent_ar:.2f})",
                        )
                    )

            person_scores[p.track_id] = score

        # Pairwise interaction check (strike in close proximity / grappling / aggressive lunge)
        n = len(ctx.persons)
        for i in range(n):
            for j in range(i + 1, n):
                p1, p2 = ctx.persons[i], ctx.persons[j]
                avg_bh = max(0.5 * (p1.bbox.height + p2.bbox.height), 1.0)
                c1, c2 = p1.bbox.center, p2.bbox.center
                dist_norm = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) / avg_bh
                iou = p1.bbox.iou(p2.bbox)
                close = dist_norm <= self.proximity_dist_ratio or iou > 0.12

                if not close:
                    continue

                peak_limb = max(person_scores.get(p1.track_id, 0.0), person_scores.get(p2.track_id, 0.0))
                closing_spd = self._closing_speed(p1.track_id, p2.track_id, avg_bh)

                pair_score = 0.0
                kind = "grappling"
                if peak_limb >= self.min_violence_score:
                    pair_score = min(1.0, 0.55 * peak_limb + 0.45 * min(1.0, (1.0 - min(dist_norm, 1.0)) + iou))
                    kind = "strike"
                elif closing_spd >= self.approach_closing_speed_norm and iou > 0.08:
                    pair_score = min(1.0, 0.50 + 0.35 * min(1.0, closing_spd / 2.0) + 0.25 * iou)
                    kind = "lunge"

                if pair_score >= self.min_violence_score:
                    person_scores[p1.track_id] = max(person_scores.get(p1.track_id, 0.0), pair_score)
                    person_scores[p2.track_id] = max(person_scores.get(p2.track_id, 0.0), pair_score)
                    events.append(
                        ViolenceEvent(
                            track_ids=[p1.track_id, p2.track_id],
                            score=pair_score,
                            kind=kind,
                            reason=f"Close-range {kind} between #{p1.track_id} & #{p2.track_id} (dist={dist_norm:.2f}bh, iou={iou:.2f})",
                        )
                    )

        return person_scores, events

    def _closing_speed(self, tid1: int, tid2: int, avg_bh: float) -> float:
        h1 = self._histories.get(tid1)
        h2 = self._histories.get(tid2)
        if not h1 or not h2 or len(h1.centers) < 3 or len(h2.centers) < 3:
            return 0.0
        x1a, y1a, _, t1a = h1.centers[-3]
        x1b, y1b, _, t1b = h1.centers[-1]
        x2a, y2a, _, _ = h2.centers[-3]
        x2b, y2b, _, _ = h2.centers[-1]
        d_prev = math.hypot(x1a - x2a, y1a - y2a) / avg_bh
        d_now = math.hypot(x1b - x2b, y1b - y2b) / avg_bh
        dt = max(t1b - t1a, 1e-3)
        return max(0.0, (d_prev - d_now) / dt)

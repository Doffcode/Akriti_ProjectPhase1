"""Pairwise spatio-temporal trajectory analyzer for detecting following / stalking behavior."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from src.core.schemas import FollowingEvent, FrameContext


@dataclass
class _TrackSample:
    ts: float
    cx: float
    cy: float
    bh: float


@dataclass
class _PairState:
    start_ts: float | None = None
    last_ts: float = 0.0
    aligned_frames: int = 0


class FollowingStalkingAnalyzer:
    """Detects sustained trailing behind a target with matched heading & speed."""

    def __init__(
        self,
        window_seconds: float = 8.0,
        min_duration_seconds: float = 5.0,
        min_dist_bh: float = 0.7,
        max_dist_bh: float = 5.5,
        max_heading_diff_deg: float = 42.0,
        min_path_alignment: float = 0.68,
        isolation_bystander_threshold: int = 4,
    ) -> None:
        self.window_seconds = window_seconds
        self.min_duration_seconds = min_duration_seconds
        self.min_dist_bh = min_dist_bh
        self.max_dist_bh = max_dist_bh
        self.min_cos = math.cos(math.radians(max_heading_diff_deg))
        self.min_path_alignment = min_path_alignment
        self.isolation_bystander_threshold = isolation_bystander_threshold

        self._tracks: dict[int, deque[_TrackSample]] = {}
        self._pair_states: dict[tuple[int, int], _PairState] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._pair_states.clear()

    def _recent_velocity(self, track_id: int, lookback_sec: float = 1.5) -> tuple[float, float, float] | None:
        """Return (vx, vy, net_disp_in_bh) over recent lookback window."""
        buf = self._tracks.get(track_id)
        if not buf or len(buf) < 2:
            return None
        latest = buf[-1]
        anchor = buf[0]
        for s in buf:
            if latest.ts - s.ts <= lookback_sec:
                anchor = s
                break
        dt = latest.ts - anchor.ts
        if dt < 0.25:
            return None
        dx = latest.cx - anchor.cx
        dy = latest.cy - anchor.cy
        disp_bh = math.hypot(dx, dy) / max(latest.bh, 1.0)
        return dx / dt, dy / dt, disp_bh

    def analyze(self, ctx: FrameContext) -> list[FollowingEvent]:
        ts = ctx.timestamp_sec
        active_ids = set()
        for p in ctx.persons:
            active_ids.add(p.track_id)
            buf = self._tracks.setdefault(p.track_id, deque())
            cx, cy = p.bbox.center
            buf.append(_TrackSample(ts=ts, cx=cx, cy=cy, bh=max(p.bbox.height, 1.0)))
            while buf and (ts - buf[0].ts) > self.window_seconds:
                buf.popleft()

        events: list[FollowingEvent] = []
        bystanders = len(ctx.persons)
        isolation_bonus = 0.15 if bystanders <= self.isolation_bystander_threshold else 0.0

        for follower in ctx.persons:
            vf = self._recent_velocity(follower.track_id)
            if vf is None or vf[2] < 0.25:  # follower must actually be moving
                continue
            vfx, vfy, _ = vf
            f_speed = math.hypot(vfx, vfy)

            for target in ctx.persons:
                if follower.track_id == target.track_id:
                    continue
                vt = self._recent_velocity(target.track_id)
                if vt is None or vt[2] < 0.25:
                    continue
                vtx, vty, _ = vt
                t_speed = math.hypot(vtx, vty)
                if f_speed < 1e-3 or t_speed < 1e-3:
                    continue

                # Heading alignment between follower and target
                cos_heading = (vfx * vtx + vfy * vty) / (f_speed * t_speed)
                if cos_heading < self.min_cos:
                    self._decay_pair((follower.track_id, target.track_id))
                    continue

                # Check follower is BEHIND target relative to target's direction of motion
                fcx, fcy = follower.bbox.center
                tcx, tcy = target.bbox.center
                vec_t_to_f_x = fcx - tcx
                vec_t_to_f_y = fcy - tcy
                dist = math.hypot(vec_t_to_f_x, vec_t_to_f_y)
                avg_bh = max(0.5 * (follower.bbox.height + target.bbox.height), 1.0)
                dist_bh = dist / avg_bh

                if not (self.min_dist_bh <= dist_bh <= self.max_dist_bh):
                    self._decay_pair((follower.track_id, target.track_id))
                    continue

                behind_cos = -(vec_t_to_f_x * vtx + vec_t_to_f_y * vty) / (max(dist, 1e-3) * t_speed)
                speed_ratio = min(f_speed, t_speed) / max(f_speed, t_speed)
                alignment_score = 0.45 * max(0.0, cos_heading) + 0.35 * max(0.0, behind_cos) + 0.20 * speed_ratio

                key = (follower.track_id, target.track_id)
                if behind_cos > 0.35 and alignment_score >= self.min_path_alignment:
                    st = self._pair_states.setdefault(key, _PairState())
                    if st.start_ts is None or (ts - st.last_ts) > 1.5:
                        st.start_ts = ts
                        st.aligned_frames = 1
                    else:
                        st.aligned_frames += 1
                    st.last_ts = ts
                    duration = ts - st.start_ts
                    if duration >= self.min_duration_seconds:
                        score = min(1.0, 0.55 + 0.25 * min(1.0, duration / (self.min_duration_seconds * 2.0)) + 0.20 * alignment_score + isolation_bonus)
                        events.append(
                            FollowingEvent(
                                follower_id=follower.track_id,
                                target_id=target.track_id,
                                duration_sec=round(duration, 2),
                                score=round(score, 3),
                                distance_norm=round(dist_bh, 2),
                                heading_alignment=round(cos_heading, 3),
                                bystander_count=bystanders,
                                reason=(
                                    f"Person #{follower.track_id} following #{target.track_id} "
                                    f"for {duration:.1f}s (dist={dist_bh:.1f}bh, align={cos_heading:.2f})"
                                ),
                            )
                        )
                else:
                    self._decay_pair(key)

        # Clean disappeared tracks
        stale = [k for k in self._pair_states if k[0] not in active_ids or k[1] not in active_ids]
        for k in stale:
            if ts - self._pair_states[k].last_ts > 3.0:
                self._pair_states.pop(k, None)

        return events

    def _decay_pair(self, key: tuple[int, int]) -> None:
        st = self._pair_states.get(key)
        if st is not None:
            st.aligned_frames = max(0, st.aligned_frames - 1)
            if st.aligned_frames == 0:
                st.start_ts = None

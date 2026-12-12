"""Multi-modal Threat Fusion Engine combining Weapon, Expression, and Movement/Following signals."""

from __future__ import annotations

import uuid
from typing import Any

from src.core.schemas import (
    ExpressionResult,
    IncidentEvent,
    MovementResult,
    ThreatLevel,
    WeaponDetection,
    WeaponState,
)


class ThreatFusionEngine:
    """Combines per-module detections into calibrated ThreatLevel + explainable reasons."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        fcfg = cfg.get("fusion", {})
        weights = fcfg.get("weights", {})
        self.w_weapon = float(weights.get("weapon", 0.45))
        self.w_movement = float(weights.get("movement", 0.35))
        self.w_expression = float(weights.get("expression", 0.20))

        thresh = fcfg.get("thresholds", {})
        self.t_medium = float(thresh.get("medium", 0.40))
        self.t_high = float(thresh.get("high", 0.65))
        self.t_critical = float(thresh.get("critical", 0.82))

        ecfg = cfg.get("modules", {}).get("expression", {})
        self.agg_thresh = float(ecfg.get("aggression_threshold", 0.55))
        self.distress_thresh = float(ecfg.get("distress_threshold", 0.55))

        self.cooldown_sec = float(cfg.get("system", {}).get("alert_cooldown_seconds", 8.0))
        self._last_alert_ts: float = -1e9

    def reset(self) -> None:
        self._last_alert_ts = -1e9

    def evaluate(
        self,
        frame_idx: int,
        timestamp_sec: float,
        weapons: list[WeaponDetection],
        expressions: list[ExpressionResult],
        movement: MovementResult,
    ) -> tuple[ThreatLevel, float, list[str], IncidentEvent | None]:
        """Fuse signals from all active modules and emit an IncidentEvent when cooldown allows."""
        reasons: list[str] = []
        categories: set[str] = set()
        involved_ids: set[int] = set()

        # 1. Weapon severity
        weapon_score = 0.0
        has_visible_weapon = False
        has_in_use = False
        has_concealed_suspect = False
        for w in weapons:
            if w.track_id is not None:
                involved_ids.add(w.track_id)
            if w.state == WeaponState.WEAPON_IN_USE:
                has_in_use = True
                has_visible_weapon = True
                weapon_score = max(weapon_score, 0.95)
                categories.add("weapon_in_use")
                reasons.append(f"WEAPON IN USE: {w.reason}")
            elif w.state in (WeaponState.WEAPON_PRESENT, WeaponState.WEAPON_PARTIALLY_OCCLUDED):
                has_visible_weapon = True
                weapon_score = max(weapon_score, 0.78 if w.state == WeaponState.WEAPON_PRESENT else 0.74)
                categories.add("weapon_present" if not w.is_partial else "weapon_partial")
                reasons.append(f"{w.state.value}: {w.reason}")
            elif w.state == WeaponState.TEMPORARILY_OCCLUDED:
                weapon_score = max(weapon_score, 0.68)
                categories.add("weapon_occluded")
                reasons.append(w.reason)
            elif w.state == WeaponState.SUSPECTED_CONCEALED_WEAPON:
                has_concealed_suspect = True
                weapon_score = max(weapon_score, 0.48)
                categories.add("suspected_concealed_weapon")
                reasons.append(w.reason)

        # 2. Movement / Violence / Following severity (continuous + local grid peak, no cliff)
        movement_score = 0.0
        has_violence = len(movement.violence_events) > 0
        has_following = len(movement.following_events) > 0

        local_grid_peak = (
            max((c for row in movement.mcov_grid_scores for c in row), default=0.0)
            if movement.mcov_grid_scores
            else 0.0
        )
        mcov_signal = max(movement.mcov_global_score, local_grid_peak * 0.90)
        if movement.mcov_abnormal or mcov_signal >= 0.40:
            movement_score = max(movement_score, min(1.0, mcov_signal))
            categories.add("crowd_or_motion_anomaly")
            reasons.append(
                f"Abnormal motion descriptor (MCOV global={movement.mcov_global_score:.2f}, local_peak={local_grid_peak:.2f})"
            )

        peak_person_viol = max(movement.person_violence_scores.values(), default=0.0)
        if peak_person_viol >= 0.42:
            movement_score = max(movement_score, peak_person_viol * 0.90)

        for ve in movement.violence_events:
            involved_ids.update(ve.track_ids)
            movement_score = max(movement_score, ve.score)
            categories.add(f"violence_{ve.kind}")
            reasons.append(ve.reason)

        for fe in movement.following_events:
            involved_ids.update([fe.follower_id, fe.target_id])
            movement_score = max(movement_score, fe.score)
            categories.add("following_stalking")
            reasons.append(fe.reason)

        # 3. Facial Expression Aggression & Victim Distress (continuous + threshold flags)
        expr_score = 0.0
        high_agg_tracks: set[int] = set()
        high_distress_tracks: set[int] = set()
        for ex in expressions:
            if not ex.quality_ok:
                continue
            expr_score = max(expr_score, ex.aggression_score, ex.distress_score * 0.85)
            if ex.aggression_score >= self.agg_thresh:
                high_agg_tracks.add(ex.track_id)
                involved_ids.add(ex.track_id)
                categories.add("facial_aggression")
                reasons.append(f"Person #{ex.track_id} aggressive expression ({ex.emotion}, score={ex.aggression_score:.2f})")
            if ex.distress_score >= self.distress_thresh:
                high_distress_tracks.add(ex.track_id)
                involved_ids.add(ex.track_id)
                categories.add("facial_distress")
                reasons.append(f"Person #{ex.track_id} distress/fear expression ({ex.distress_score:.2f})")

        # 4. Cross-module escalation & weighted score
        weighted = self.w_weapon * weapon_score + self.w_movement * movement_score + self.w_expression * expr_score
        peak = max(weapon_score, movement_score)
        score = max(weighted, peak * 0.92)

        if has_in_use:
            score = max(score, 0.94)
        elif has_visible_weapon and (has_violence or bool(high_agg_tracks)):
            score = max(score, 0.88)
        elif has_concealed_suspect and (has_following or has_violence or bool(high_agg_tracks)):
            score = max(score, 0.72)
        elif has_following and (
            any(fe.follower_id in high_agg_tracks or fe.target_id in high_distress_tracks for fe in movement.following_events)
        ):
            score = max(score, 0.74)

        score = round(min(1.0, score), 3)

        if score >= self.t_critical:
            level = ThreatLevel.CRITICAL
        elif score >= self.t_high:
            level = ThreatLevel.HIGH
        elif score >= self.t_medium:
            level = ThreatLevel.MEDIUM
        elif score >= 0.18:
            level = ThreatLevel.LOW
        else:
            level = ThreatLevel.NONE

        incident: IncidentEvent | None = None
        if level in (ThreatLevel.MEDIUM, ThreatLevel.HIGH, ThreatLevel.CRITICAL):
            if (timestamp_sec - self._last_alert_ts) >= self.cooldown_sec:
                self._last_alert_ts = timestamp_sec
                incident = IncidentEvent(
                    event_id=uuid.uuid4().hex[:12],
                    timestamp_sec=timestamp_sec,
                    frame_idx=frame_idx,
                    threat_level=level,
                    score=score,
                    track_ids=sorted(involved_ids),
                    categories=sorted(categories),
                    reasons=reasons,
                )

        return level, score, reasons, incident

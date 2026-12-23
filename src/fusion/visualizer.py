"""Frame annotation renderer for Weapon, Expression, Movement/Following, and Threat HUD."""

from __future__ import annotations

import cv2
import numpy as np

from src.core.schemas import (
    FrameContext,
    PipelineResult,
    ThreatLevel,
    WeaponState,
)

_POSE_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

_LEVEL_COLORS = {
    ThreatLevel.NONE: (90, 200, 90),
    ThreatLevel.LOW: (0, 210, 210),
    ThreatLevel.MEDIUM: (0, 165, 255),
    ThreatLevel.HIGH: (0, 80, 255),
    ThreatLevel.CRITICAL: (0, 0, 255),
}

_WEAPON_COLORS = {
    WeaponState.WEAPON_PRESENT: (0, 140, 255),
    WeaponState.WEAPON_PARTIALLY_OCCLUDED: (0, 200, 255),
    WeaponState.WEAPON_IN_USE: (0, 0, 255),
    WeaponState.TEMPORARILY_OCCLUDED: (180, 130, 255),
    WeaponState.SUSPECTED_CONCEALED_WEAPON: (0, 220, 255),
}


def _draw_label(vis: np.ndarray, text: str, x: int, y: int, scale: float, color: tuple[int, int, int], thickness: int = 1) -> None:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y_top = max(0, y - th - 4)
    x_clamped = max(0, min(x, max(0, vis.shape[1] - tw - 4)))
    cv2.rectangle(vis, (x_clamped, y_top), (min(vis.shape[1] - 1, x_clamped + tw + 4), y_top + th + baseline + 3), (15, 18, 24), -1)
    cv2.putText(vis, text, (x_clamped + 2, y_top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def annotate_frame(ctx: FrameContext, result: PipelineResult) -> np.ndarray:
    """Draw tracked persons, pose skeletons, weapons, expressions, following arrows, and HUD."""
    vis = ctx.frame_bgr.copy()
    h, w = vis.shape[:2]
    lbl_scale = max(0.32, min(0.55, w / 1100.0))
    lbl_thick = 2 if lbl_scale >= 0.48 else 1
    hud_bar_h = max(22, min(36, int(h * 0.11)))

    expr_map = {e.track_id: e for e in result.expressions}
    person_centers = {p.track_id: p.bbox.center for p in ctx.persons}

    # 1. Persons & Pose
    for p in ctx.persons:
        x1, y1, x2, y2 = p.bbox.as_int_tuple()
        v_score = result.movement.person_violence_scores.get(p.track_id, 0.0)
        color = (0, 80, 255) if v_score >= 0.58 else (80, 220, 120)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        tag = f"ID:{p.track_id}"
        ex = expr_map.get(p.track_id)
        if ex and ex.quality_ok:
            tag += f" | {ex.emotion} ({ex.aggression_score:.2f})"
        _draw_label(vis, tag, x1, max(hud_bar_h + 14, y1 - 2), lbl_scale, color, lbl_thick)

        if p.keypoints is not None:
            for i, j in _POSE_EDGES:
                pi = p.keypoints.point(i, 0.25)
                pj = p.keypoints.point(j, 0.25)
                if pi and pj:
                    cv2.line(vis, (int(pi[0]), int(pi[1])), (int(pj[0]), int(pj[1])), (200, 200, 200), 1)

    # 2. Weapons
    for wp in result.weapons:
        if wp.bbox is None:
            continue
        x1, y1, x2, y2 = wp.bbox.as_int_tuple()
        wcol = _WEAPON_COLORS.get(wp.state, (0, 0, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), wcol, 2)
        short_state = (
            wp.state.value
            .replace("WEAPON_PARTIALLY_OCCLUDED", "PART_OCC")
            .replace("SUSPECTED_CONCEALED_WEAPON", "CONCEALED?")
            .replace("TEMPORARILY_OCCLUDED", "TEMP_OCC")
        )
        _draw_label(
            vis,
            f"{short_state}:{wp.label} {wp.conf:.2f}",
            x1,
            max(hud_bar_h + 14, y1 - 2),
            lbl_scale,
            wcol,
            lbl_thick,
        )

    # 3. Following arrows
    for fe in result.movement.following_events:
        pf = person_centers.get(fe.follower_id)
        pt = person_centers.get(fe.target_id)
        if pf and pt:
            cv2.arrowedLine(
                vis,
                (int(pf[0]), int(pf[1])),
                (int(pt[0]), int(pt[1])),
                (0, 140, 255),
                3,
                tipLength=0.25,
            )

    # 4. Top status HUD bar (auto-scaled to always fit frame width cleanly)
    hud_col = _LEVEL_COLORS.get(result.threat_level, (255, 255, 255))
    cv2.rectangle(vis, (0, 0), (w, hud_bar_h), (20, 20, 20), -1)
    hud_text = (
        f"THREAT: {result.threat_level.value} ({result.threat_score:.2f}) | "
        f"People: {result.persons_count} | MCOV: {result.movement.mcov_global_score:.2f}"
    )
    hud_scale = 0.62
    hud_thick = 2
    while hud_scale > 0.30:
        (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_thick)
        if tw <= w - 16:
            break
        hud_scale -= 0.04
        hud_thick = 1 if hud_scale < 0.48 else 2
    (_, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_thick)
    cv2.putText(vis, hud_text, (8, (hud_bar_h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_col, hud_thick, cv2.LINE_AA)
    return vis

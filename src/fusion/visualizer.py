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


def annotate_frame(ctx: FrameContext, result: PipelineResult) -> np.ndarray:
    """Draw tracked persons, pose skeletons, weapons, expressions, following arrows, and HUD."""
    vis = ctx.frame_bgr.copy()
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
            tag += f" | {ex.emotion} (agg:{ex.aggression_score:.2f})"
        cv2.putText(vis, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if p.keypoints is not None:
            for i, j in _POSE_EDGES:
                pi = p.keypoints.point(i, 0.25)
                pj = p.keypoints.point(j, 0.25)
                if pi and pj:
                    cv2.line(vis, (int(pi[0]), int(pi[1])), (int(pj[0]), int(pj[1])), (200, 200, 200), 1)

    # 2. Weapons
    for w in result.weapons:
        if w.bbox is None:
            continue
        x1, y1, x2, y2 = w.bbox.as_int_tuple()
        wcol = _WEAPON_COLORS.get(w.state, (0, 0, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), wcol, 2)
        cv2.putText(
            vis,
            f"{w.state.value}:{w.label} {w.conf:.2f}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            wcol,
            2,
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

    # 4. Top status HUD bar
    hud_col = _LEVEL_COLORS.get(result.threat_level, (255, 255, 255))
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (20, 20, 20), -1)
    hud_text = (
        f"THREAT: {result.threat_level.value} ({result.threat_score:.2f}) | "
        f"People: {result.persons_count} | MCOV: {result.movement.mcov_global_score:.2f}"
    )
    cv2.putText(vis, hud_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, hud_col, 2)
    return vis

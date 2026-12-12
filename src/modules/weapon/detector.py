"""Module 1: Indian-context Weapon Detector (Normal Presence, In-Use, Partially Occluded & Concealed)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import PROJECT_ROOT, resolve_device
from src.core.schemas import (
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    BBox,
    FrameContext,
    TrackedPerson,
    WeaponDetection,
    WeaponState,
)
from src.modules.base import BaseModule

from .concealed import ConcealedWeaponCueAnalyzer

# Mapping from COCO pretrained fallback IDs when custom Indian weapon weights aren't trained yet
_COCO_WEAPON_MAP = {
    43: "knife",
    34: "blunt_object",  # baseball bat / stick proxy
}

# Canonical Indian-context label normalization
_LABEL_ALIASES = {
    "gun": "gun",
    "pistol": "gun",
    "handgun": "gun",
    "rifle": "gun",
    "firearm": "gun",
    "knife": "knife",
    "blade": "knife",
    "machete": "knife",
    "dagger": "knife",
    "blunt_object": "blunt_object",
    "stick": "blunt_object",
    "lathi": "blunt_object",
    "rod": "blunt_object",
    "iron_rod": "blunt_object",
    "bat": "blunt_object",
    "baseball bat": "blunt_object",
}


@dataclass
class _TrackWeaponMemory:
    last_label: str
    last_conf: float
    last_bbox: BBox
    last_seen_frame: int
    consecutive_hits: int = 1
    confirmed: bool = False


def normalize_weapon_label(raw_label: str) -> str | None:
    return _LABEL_ALIASES.get(raw_label.strip().lower())


def deduplicate_weapon_boxes(candidates: list[tuple[str, float, BBox, bool]], iou_thresh: float = 0.45) -> list[tuple[str, float, BBox, bool]]:
    """NMS across full-frame and zoomed-ROI candidates, keeping highest-confidence boxes."""
    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)
    kept: list[tuple[str, float, BBox, bool]] = []
    for label, conf, box, is_partial in ordered:
        if any(label == k_lbl and box.iou(k_box) >= iou_thresh for k_lbl, _, k_box, _ in kept):
            continue
        kept.append((label, conf, box, is_partial))
    return kept


def associate_weapon_to_person(
    weapon_box: BBox, persons: list[TrackedPerson], wrist_link_ratio: float
) -> tuple[TrackedPerson | None, str | None, float]:
    """Match a detected weapon to the closest person and wrist side ('left'|'right'|None)."""
    wx, wy = weapon_box.center
    best_person: TrackedPerson | None = None
    best_side: str | None = None
    best_dist = float("inf")

    for person in persons:
        bh = max(person.bbox.height, 1.0)
        expanded = person.bbox.expand(0.15, 10**6, 10**6)
        in_person = expanded.contains_point(wx, wy) or weapon_box.iou(person.bbox) > 0.05

        if person.keypoints is not None:
            for side, wrist_pt in person.keypoints.wrists(0.20).items():
                if wrist_pt is None:
                    continue
                dist_norm = math.hypot(wx - wrist_pt[0], wy - wrist_pt[1]) / bh
                if dist_norm <= wrist_link_ratio and dist_norm < best_dist:
                    best_dist = dist_norm
                    best_person = person
                    best_side = side

        if in_person and best_person is None:
            px, py = person.bbox.center
            dist_norm = math.hypot(wx - px, wy - py) / bh
            if dist_norm < best_dist:
                best_dist = dist_norm
                best_person = person
                best_side = None

    return best_person, best_side, best_dist


def _arm_elevation_deg(person: TrackedPerson, side: str) -> float:
    """Angle in degrees from downward vertical (0=hanging down, 90=horizontal aim, >110=raised overhead)."""
    if person.keypoints is None:
        return 0.0
    s_idx = KP_LEFT_SHOULDER if side == "left" else KP_RIGHT_SHOULDER
    w_idx = KP_LEFT_WRIST if side == "left" else KP_RIGHT_WRIST
    shoulder = person.keypoints.point(s_idx, 0.25)
    wrist = person.keypoints.point(w_idx, 0.25)
    if shoulder is None or wrist is None:
        return 0.0
    dx = wrist[0] - shoulder[0]
    dy = wrist[1] - shoulder[1]  # positive y is downward in image coords
    if dx == 0 and dy == 0:
        return 0.0
    return math.degrees(math.atan2(abs(dx), max(dy, -1e6) if dy > 0 else dy))


class WeaponDetectorModule(BaseModule):
    """Detects weapons (gun, knife, blunt_object/lathi) with occlusion & concealed-carry logic."""

    name = "weapon"

    def __init__(self, cfg: dict[str, Any]) -> None:
        wcfg = cfg.get("modules", {}).get("weapon", {})
        super().__init__(enabled=bool(wcfg.get("enabled", True)))
        self.device = resolve_device(cfg.get("system", {}).get("device", "auto"))

        model_rel = wcfg.get("model_path", "weights/weapon_indian_yolov8.pt")
        fallback_rel = wcfg.get("fallback_model_path", "yolov8n.pt")
        custom_path = PROJECT_ROOT / model_rel
        self._using_custom_weights = custom_path.exists()
        self._model_path = str(custom_path if self._using_custom_weights else fallback_rel)
        self._model = None

        self.conf_threshold = float(wcfg.get("conf_threshold", 0.22))
        self.partial_conf = float(wcfg.get("partial_occlusion_conf", 0.16))
        self.enable_roi_zoom = bool(wcfg.get("enable_roi_zoom", True))
        self.enable_wrist_zoom = bool(wcfg.get("enable_wrist_zoom", True))
        self.roi_zoom_pad = float(wcfg.get("roi_zoom_padding", 0.28))
        self.persistence_frames = int(wcfg.get("temporal_persistence_frames", 2))
        self.occlusion_memory_frames = int(wcfg.get("occlusion_memory_frames", 15))
        self.wrist_link_ratio = float(wcfg.get("wrist_link_distance_ratio", 0.45))
        self.in_use_vel_norm = float(wcfg.get("in_use_wrist_velocity_norm", 0.55))
        self.in_use_elev_deg = float(wcfg.get("in_use_arm_elevation_deg", 55.0))

        ccfg = wcfg.get("concealed_flag", {})
        self.concealed_enabled = bool(ccfg.get("enabled", True))
        self.post_sighting_window = int(ccfg.get("post_sighting_concealment_frames", 20))
        self.concealed_analyzer = ConcealedWeaponCueAnalyzer(
            history_window=int(ccfg.get("history_window_frames", 45)),
            gait_asymmetry_ratio=float(ccfg.get("gait_asymmetry_ratio", 2.4)),
            min_walking_hip_disp=float(ccfg.get("min_walking_hip_displacement", 0.15)),
            waist_reach_frames=int(ccfg.get("waist_reach_frames", 10)),
        )

        self._wrist_history: dict[tuple[int, str], deque[tuple[float, float, float]]] = {}
        self._track_memory: dict[int, _TrackWeaponMemory] = {}
        self._raw_hit_streak: dict[int, int] = {}

    def reset(self) -> None:
        self._wrist_history.clear()
        self._track_memory.clear()
        self._raw_hit_streak.clear()
        self.concealed_analyzer.reset()

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self._model_path)
        return self._model

    def _run_yolo_candidates(self, img_bgr: np.ndarray, conf: float) -> list[tuple[str, float, BBox]]:
        model = self._ensure_model()
        classes = None if self._using_custom_weights else list(_COCO_WEAPON_MAP.keys())
        results = model.predict(source=img_bgr, conf=conf, classes=classes, device=self.device, verbose=False)
        out: list[tuple[str, float, BBox]] = []
        if not results or results[0].boxes is None:
            return out
        res = results[0]
        names = res.names or {}
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.int().cpu().tolist()
        for box, score, cls_id in zip(xyxy, confs, clss):
            if self._using_custom_weights:
                label = normalize_weapon_label(str(names.get(cls_id, "")))
            else:
                label = _COCO_WEAPON_MAP.get(cls_id)
            if label is None:
                continue
            out.append((label, float(score), BBox(float(box[0]), float(box[1]), float(box[2]), float(box[3]))))
        return out

    def _update_wrist_velocity(self, person: TrackedPerson, side: str, ts: float) -> float:
        if person.keypoints is None:
            return 0.0
        pt = person.keypoints.wrists(0.20).get(side)
        if pt is None:
            return 0.0
        key = (person.track_id, side)
        buf = self._wrist_history.setdefault(key, deque(maxlen=6))
        buf.append((pt[0], pt[1], ts))
        if len(buf) < 2:
            return 0.0
        x0, y0, t0 = buf[0]
        x1, y1, t1 = buf[-1]
        dt = max(t1 - t0, 1e-3)
        bh = max(person.bbox.height, 1.0)
        return (math.hypot(x1 - x0, y1 - y0) / bh) / dt

    def _is_occluded_by_overlap(self, wbox: BBox, persons: list[TrackedPerson], owner: TrackedPerson | None) -> bool:
        for p in persons:
            if owner is not None and p.track_id == owner.track_id:
                continue
            if wbox.iou(p.bbox) > 0.10:
                return True
        return False

    def process(self, ctx: FrameContext) -> list[WeaponDetection]:
        if not self.enabled:
            return []

        h, w = ctx.frame_bgr.shape[:2]
        candidates: list[tuple[str, float, BBox, bool]] = []

        # 1) Full-frame pass
        for label, score, box in self._run_yolo_candidates(ctx.frame_bgr, self.conf_threshold):
            candidates.append((label, score, box, False))

        # 2) Zoomed Person/Hand-Torso & Wrist ROI passes for small/partially occluded weapons
        if self.enable_roi_zoom:
            for person in ctx.persons:
                roi_box = person.bbox.expand(self.roi_zoom_pad, w, h)
                x1, y1, x2, y2 = roi_box.as_int_tuple()
                crop = ctx.frame_bgr[y1:y2, x1:x2]
                if crop.size > 0 and min(crop.shape[:2]) >= 32:
                    for label, score, rel_box in self._run_yolo_candidates(crop, self.partial_conf):
                        abs_box = BBox(rel_box.x1 + x1, rel_box.y1 + y1, rel_box.x2 + x1, rel_box.y2 + y1)
                        candidates.append((label, score, abs_box, True))

                if self.enable_wrist_zoom and person.keypoints is not None:
                    half = max(32.0, person.bbox.height * 0.24)
                    for wrist_pt in person.keypoints.wrists(0.20).values():
                        if wrist_pt is None:
                            continue
                        wx1 = max(0, int(wrist_pt[0] - half))
                        wy1 = max(0, int(wrist_pt[1] - half))
                        wx2 = min(w, int(wrist_pt[0] + half))
                        wy2 = min(h, int(wrist_pt[1] + half))
                        wcrop = ctx.frame_bgr[wy1:wy2, wx1:wx2]
                        if wcrop.size == 0 or min(wcrop.shape[:2]) < 28:
                            continue
                        for label, score, rel_box in self._run_yolo_candidates(wcrop, self.partial_conf):
                            abs_box = BBox(rel_box.x1 + wx1, rel_box.y1 + wy1, rel_box.x2 + wx1, rel_box.y2 + wy1)
                            candidates.append((label, score, abs_box, True))

        deduped = deduplicate_weapon_boxes(candidates)
        detections: list[WeaponDetection] = []
        seen_track_ids: set[int] = set()

        for label, score, wbox, from_roi_zoom in deduped:
            owner, wrist_side, _ = associate_weapon_to_person(wbox, ctx.persons, self.wrist_link_ratio)
            tid = owner.track_id if owner is not None else None
            if tid is not None:
                seen_track_ids.add(tid)
                streak = self._raw_hit_streak.get(tid, 0) + 1
                self._raw_hit_streak[tid] = streak
                mem = self._track_memory.get(tid)
                confirmed = streak >= self.persistence_frames or (mem is not None and mem.confirmed)
                self._track_memory[tid] = _TrackWeaponMemory(
                    last_label=label,
                    last_conf=score,
                    last_bbox=wbox,
                    last_seen_frame=ctx.frame_idx,
                    consecutive_hits=streak,
                    confirmed=confirmed,
                )

            # Determine IN_USE vs PARTIALLY_OCCLUDED vs PRESENT
            in_use = False
            reason_parts = [f"{label} ({score:.2f})"]
            if owner is not None and wrist_side is not None:
                vel = self._update_wrist_velocity(owner, wrist_side, ctx.timestamp_sec)
                elev = _arm_elevation_deg(owner, wrist_side)
                if vel >= self.in_use_vel_norm or elev >= self.in_use_elev_deg:
                    in_use = True
                    reason_parts.append(f"{wrist_side}_wrist vel={vel:.2f}/s elev={elev:.0f}deg")

            is_partial = from_roi_zoom or self._is_occluded_by_overlap(wbox, ctx.persons, owner)
            if in_use:
                state = WeaponState.WEAPON_IN_USE
            elif is_partial:
                state = WeaponState.WEAPON_PARTIALLY_OCCLUDED
                reason_parts.append("partially_visible_or_occluded")
            else:
                state = WeaponState.WEAPON_PRESENT

            detections.append(
                WeaponDetection(
                    label=label,
                    conf=score,
                    state=state,
                    bbox=wbox,
                    track_id=tid,
                    is_partial=is_partial,
                    reason=", ".join(reason_parts),
                )
            )

        # 3) Occlusion Track Memory & Post-Sighting Concealment Check
        person_by_id = {p.track_id: p for p in ctx.persons}
        stale_ids: list[int] = []
        for tid, mem in self._track_memory.items():
            if tid in seen_track_ids:
                continue
            self._raw_hit_streak[tid] = 0
            gap = ctx.frame_idx - mem.last_seen_frame
            if not mem.confirmed or gap > max(self.occlusion_memory_frames, self.post_sighting_window):
                stale_ids.append(tid)
                continue

            person = person_by_id.get(tid)
            concealed_after_sighting = False
            if person is not None and person.keypoints is not None:
                hips = [p for p in person.keypoints.hips(0.20).values() if p is not None]
                wrists = [p for p in person.keypoints.wrists(0.20).values() if p is not None]
                bh = max(person.bbox.height, 1.0)
                for hp in hips:
                    for wp in wrists:
                        if math.hypot(hp[0] - wp[0], hp[1] - wp[1]) / bh < 0.22:
                            concealed_after_sighting = True
                            break

            if concealed_after_sighting and gap <= self.post_sighting_window:
                detections.append(
                    WeaponDetection(
                        label=mem.last_label,
                        conf=mem.last_conf * 0.85,
                        state=WeaponState.SUSPECTED_CONCEALED_WEAPON,
                        bbox=person.bbox if person else mem.last_bbox,
                        track_id=tid,
                        is_partial=True,
                        concealed_cues=["post_sighting_hand_to_waist_concealment"],
                        reason=f"Confirmed {mem.last_label} vanished as hand moved to waist/torso",
                    )
                )
            elif gap <= self.occlusion_memory_frames and person is not None:
                detections.append(
                    WeaponDetection(
                        label=mem.last_label,
                        conf=mem.last_conf * 0.80,
                        state=WeaponState.TEMPORARILY_OCCLUDED,
                        bbox=person.bbox,
                        track_id=tid,
                        is_partial=True,
                        reason=f"Previously confirmed {mem.last_label} temporarily occluded ({gap}f)",
                    )
                )

        for tid in stale_ids:
            self._track_memory.pop(tid, None)

        # 4) Concealed-carry biomechanical gait & waistband-reach cues on tracked persons
        if self.concealed_enabled:
            already_flagged = {d.track_id for d in detections if d.track_id is not None}
            for person in ctx.persons:
                if person.track_id in already_flagged:
                    continue
                flagged, conf, cues = self.concealed_analyzer.update_and_check(person)
                if flagged:
                    detections.append(
                        WeaponDetection(
                            label="concealed_suspect",
                            conf=conf,
                            state=WeaponState.SUSPECTED_CONCEALED_WEAPON,
                            bbox=person.bbox,
                            track_id=person.track_id,
                            is_partial=True,
                            concealed_cues=cues,
                            reason=f"Gait/posture concealed-carry cues: {', '.join(cues)}",
                        )
                    )

        return detections

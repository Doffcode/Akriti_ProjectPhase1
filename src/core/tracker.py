"""Shared YOLOv8-Pose + ByteTrack person tracking and quality-gated face extraction."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

import cv2
import numpy as np

from .config import PROJECT_ROOT, resolve_device
from .schemas import (
    KP_LEFT_EAR,
    KP_LEFT_EYE,
    KP_LEFT_SHOULDER,
    KP_NOSE,
    KP_RIGHT_EAR,
    KP_RIGHT_EYE,
    KP_RIGHT_SHOULDER,
    BBox,
    FrameContext,
    Keypoints,
    TrackedPerson,
)


def _laplacian_sharpness(img_bgr: np.ndarray) -> float:
    if img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class PersonTrackerPose:
    """Tracks people with persistent ByteTrack IDs and extracts 17-point skeletons + face crops."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        core_cfg = cfg.get("core", {})
        self.device = resolve_device(cfg.get("system", {}).get("device", "auto"))
        self.pose_model_name = core_cfg.get("pose_model", "yolov8n-pose.pt")
        raw_tracker = str(core_cfg.get("tracker_config", "bytetrack.yaml"))
        local_tracker = PROJECT_ROOT / raw_tracker
        self.tracker_cfg = str(local_tracker) if local_tracker.exists() else raw_tracker
        self.person_conf = float(core_cfg.get("person_conf", 0.35))
        self.face_min_size = int(core_cfg.get("face_min_size_px", 28))
        self.face_min_sharpness = float(core_cfg.get("face_blur_min_laplacian", 25.0))

        self._model = None
        self._face_cascade = self._load_face_cascade()

    @staticmethod
    def _load_face_cascade() -> cv2.CascadeClassifier | None:
        cv_data = getattr(cv2, "data", None)
        candidates = []
        if cv_data is not None and hasattr(cv_data, "haarcascades"):
            candidates.append(Path(cv_data.haarcascades) / "haarcascade_frontalface_default.xml")
        candidates.extend([
            Path(cv2.__file__).resolve().parents[3] / "share" / "opencv4" / "haarcascades" / "haarcascade_frontalface_default.xml",
            Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
            Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
        ])
        for p in candidates:
            if p.exists():
                clf = cv2.CascadeClassifier(str(p))
                if not clf.empty():
                    return clf
        return None

    def reset(self) -> None:
        """Reset Ultralytics BoT-SORT / ByteTrack state between separate video streams."""
        if self._model is not None:
            pred = getattr(self._model, "predictor", None)
            trackers = getattr(pred, "trackers", None) if pred is not None else None
            if trackers:
                for tr in trackers:
                    if hasattr(tr, "reset"):
                        tr.reset()

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.pose_model_name)
        return self._model

    def _extract_face(
        self, frame_bgr: np.ndarray, person_bbox: BBox, kps: Keypoints | None
    ) -> tuple[BBox | None, np.ndarray | None, bool]:
        h, w = frame_bgr.shape[:2]
        face_box: BBox | None = None

        if kps is not None:
            head_pts = [
                p
                for p in (
                    kps.point(KP_NOSE, 0.25),
                    kps.point(KP_LEFT_EYE, 0.25),
                    kps.point(KP_RIGHT_EYE, 0.25),
                    kps.point(KP_LEFT_EAR, 0.25),
                    kps.point(KP_RIGHT_EAR, 0.25),
                )
                if p is not None
            ]
            if len(head_pts) >= 2:
                xs = [p[0] for p in head_pts]
                ys = [p[1] for p in head_pts]
                span = max(max(xs) - min(xs), max(ys) - min(ys), person_bbox.width * 0.22)
                cx = sum(xs) / len(xs)
                cy = sum(ys) / len(ys)
                half = max(span * 0.75, 16.0)
                face_box = BBox(
                    x1=max(0.0, cx - half),
                    y1=max(0.0, cy - half * 1.05),
                    x2=min(float(w), cx + half),
                    y2=min(float(h), cy + half * 1.10),
                )

        if face_box is None and person_bbox.height >= 50:
            x1, y1, x2, y2 = person_bbox.as_int_tuple()
            head_y2 = min(h, y1 + max(24, int(person_bbox.height * 0.34)))
            head_roi = frame_bgr[max(0, y1) : head_y2, max(0, x1) : min(w, x2)]
            if head_roi.size > 0 and self._face_cascade is not None and not self._face_cascade.empty():
                gray = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
                faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=3, minSize=(20, 20))
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    face_box = BBox(float(x1 + fx), float(y1 + fy), float(x1 + fx + fw), float(y1 + fy + fh))

        if face_box is None:
            return None, None, False

        fx1, fy1, fx2, fy2 = face_box.as_int_tuple()
        crop = frame_bgr[max(0, fy1) : min(h, fy2), max(0, fx1) : min(w, fx2)]
        if crop.size == 0:
            return face_box, None, False

        size_ok = min(crop.shape[0], crop.shape[1]) >= self.face_min_size
        blur_ok = _laplacian_sharpness(crop) >= self.face_min_sharpness
        pose_ok = True
        if kps is not None:
            ls = kps.point(KP_LEFT_SHOULDER, 0.2)
            rs = kps.point(KP_RIGHT_SHOULDER, 0.2)
            nose = kps.point(KP_NOSE, 0.2)
            if ls and rs and nose:
                pose_ok = math.hypot(ls[0] - rs[0], ls[1] - rs[1]) > 10.0

        return face_box, crop, bool(size_ok and blur_ok and pose_ok)

    def process_frame(self, frame_bgr: np.ndarray, frame_idx: int, timestamp_sec: float, fps: float) -> FrameContext:
        """Run YOLOv8-Pose + ByteTrack on a frame and return a FrameContext."""
        model = self._ensure_model()
        results = model.track(
            source=frame_bgr,
            persist=True,
            tracker=self.tracker_cfg,
            conf=self.person_conf,
            classes=[0],
            device=self.device,
            verbose=False,
        )
        persons: list[TrackedPerson] = []
        if results:
            res = results[0]
            boxes = res.boxes
            kps_all = (
                res.keypoints.data.cpu().numpy()
                if res.keypoints is not None and res.keypoints.data is not None
                else None
            )
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else list(range(len(xyxy)))
                for idx, (box, conf, tid) in enumerate(zip(xyxy, confs, ids)):
                    bbox = BBox(float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    kps = Keypoints(kps_all[idx]) if kps_all is not None and idx < len(kps_all) else None
                    face_box, face_crop, face_ok = self._extract_face(frame_bgr, bbox, kps)
                    persons.append(
                        TrackedPerson(
                            track_id=int(tid),
                            bbox=bbox,
                            conf=float(conf),
                            keypoints=kps,
                            face_bbox=face_box,
                            face_crop=face_crop,
                            face_quality_ok=face_ok,
                        )
                    )

        return FrameContext(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            frame_bgr=frame_bgr,
            fps=fps,
            persons=persons,
        )

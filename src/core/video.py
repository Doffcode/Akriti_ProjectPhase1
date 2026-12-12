"""Video ingest (MP4/AVI, webcam, RTSP) and rolling frame buffer utilities."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def resize_max_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    return cv2.resize(frame, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


class VideoSource:
    """Iterates frames from a video file, webcam index, or RTSP URL at target FPS."""

    def __init__(self, source: str | int, target_fps: float = 15.0, max_width: int = 1280) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.target_fps = target_fps
        self.max_width = max_width
        self.cap: cv2.VideoCapture | None = None
        self.native_fps: float = target_fps
        self.effective_fps: float = target_fps

    def __enter__(self) -> VideoSource:
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.native_fps = fps if fps and 1.0 < fps < 240.0 else max(self.target_fps, 15.0)
        return self

    def __exit__(self, *args: object) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if self.cap is None:
            raise RuntimeError("VideoSource must be used inside a context manager.")
        stride = 1
        if self.target_fps > 0 and self.native_fps > self.target_fps * 1.15:
            stride = max(1, int(round(self.native_fps / self.target_fps)))
        self.effective_fps = self.native_fps / stride

        raw_idx = 0
        emitted_idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            if raw_idx % stride == 0:
                resized = resize_max_width(frame, self.max_width)
                yield emitted_idx, raw_idx / self.native_fps, resized
                emitted_idx += 1
            raw_idx += 1


class RollingFrameBuffer:
    """Stores recent annotated frames for saving short MP4 evidence clips."""

    def __init__(self, maxlen: int = 90) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=max(1, maxlen))

    def append(self, frame: np.ndarray) -> None:
        self._buf.append(frame.copy())

    def dump_mp4(self, out_path: str | Path, fps: float = 15.0) -> str | None:
        if not self._buf:
            return None
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = list(self._buf)
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, max(1.0, fps), (w, h))
        for f in frames:
            writer.write(f)
        writer.release()
        return str(path)

"""Paper 2 implementation: GMM foreground + Weighted Lucas-Kanade Optical Flow + MCOV + SGD Logistic Regression."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


def compute_weighted_lucas_kanade(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    ksize: int = 9,
    sigma: float = 2.0,
    reg: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Gaussian-weighted Lucas-Kanade optical flow (Kumaran & Reddy 2021, Eq. 15-17)."""
    i0 = prev_gray.astype(np.float32) / 255.0
    i1 = curr_gray.astype(np.float32) / 255.0
    avg = 0.5 * (i0 + i1)

    ix = cv2.Sobel(avg, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    iy = cv2.Sobel(avg, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    it = i1 - i0

    s_ix2 = cv2.GaussianBlur(ix * ix, (ksize, ksize), sigma) + reg
    s_iy2 = cv2.GaussianBlur(iy * iy, (ksize, ksize), sigma) + reg
    s_ixy = cv2.GaussianBlur(ix * iy, (ksize, ksize), sigma)
    s_ixt = cv2.GaussianBlur(ix * it, (ksize, ksize), sigma)
    s_iyt = cv2.GaussianBlur(iy * it, (ksize, ksize), sigma)

    det = s_ix2 * s_iy2 - s_ixy * s_ixy
    valid = np.abs(det) > 1e-6
    u = np.zeros_like(det, dtype=np.float32)
    v = np.zeros_like(det, dtype=np.float32)

    u[valid] = (-s_iy2[valid] * s_ixt[valid] + s_ixy[valid] * s_iyt[valid]) / det[valid]
    v[valid] = (s_ixy[valid] * s_ixt[valid] - s_ix2[valid] * s_iyt[valid]) / det[valid]
    u = np.clip(u, -15.0, 15.0)
    v = np.clip(v, -15.0, 15.0)
    return u, v


def _mcov_vector_from_features(feature_stack: np.ndarray) -> np.ndarray:
    """Compute upper-triangular covariance descriptor from (N, d) pixel feature samples."""
    d = feature_stack.shape[1]
    out_dim = d * (d + 1) // 2
    if feature_stack.shape[0] < 4:
        return np.zeros(out_dim, dtype=np.float32)
    cov = np.cov(feature_stack, rowvar=False)
    if cov.ndim == 0:
        return np.zeros(out_dim, dtype=np.float32)
    tri_idx = np.triu_indices(d)
    return np.nan_to_num(cov[tri_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_roi_feature_samples(
    u: np.ndarray,
    v: np.ndarray,
    fg_mask: np.ndarray | None,
    mode: str = "F2",
    bounds: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Build pixel feature rows for F1(4x4), F2(8x8), or F3(14x14) from Table 1 of Paper 2."""
    h, w = u.shape
    y0, y1, x0, x1 = bounds if bounds is not None else (0, h, 0, w)
    u_roi = u[y0:y1, x0:x1]
    v_roi = v[y0:y1, x0:x1]
    rh, rw = u_roi.shape
    if rh < 3 or rw < 3:
        return np.empty((0, 8), dtype=np.float32)

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    yy /= max(float(rh), 1.0)
    xx /= max(float(rw), 1.0)

    cols = [yy, xx, u_roi, v_roi]
    if mode in ("F2", "F3"):
        ux = cv2.Sobel(u_roi, cv2.CV_32F, 1, 0, ksize=3)
        uy = cv2.Sobel(u_roi, cv2.CV_32F, 0, 1, ksize=3)
        vx = cv2.Sobel(v_roi, cv2.CV_32F, 1, 0, ksize=3)
        vy = cv2.Sobel(v_roi, cv2.CV_32F, 0, 1, ksize=3)
        cols.extend([ux, uy, vx, vy])
    if mode == "F3":
        uxx = cv2.Sobel(ux, cv2.CV_32F, 1, 0, ksize=3)
        uyy = cv2.Sobel(uy, cv2.CV_32F, 0, 1, ksize=3)
        vxx = cv2.Sobel(vx, cv2.CV_32F, 1, 0, ksize=3)
        vyy = cv2.Sobel(vy, cv2.CV_32F, 0, 1, ksize=3)
        uxy = cv2.Sobel(ux, cv2.CV_32F, 0, 1, ksize=3)
        vxy = cv2.Sobel(vx, cv2.CV_32F, 0, 1, ksize=3)
        cols.extend([uxx, uyy, vxx, vyy, uxy, vxy])

    stacked = np.stack(cols, axis=-1)
    if fg_mask is not None:
        m = fg_mask[y0:y1, x0:x1] > 0
        if np.any(m):
            return stacked[m]
    return stacked.reshape(-1, stacked.shape[-1])


class Paper2MCOVPipeline:
    """GMM + Weighted Lucas-Kanade + Multi-RoI Covariance (MCOV) + SGD Logistic Regression."""

    def __init__(
        self,
        window_frames: int = 4,
        feature_mode: str = "F2",
        grid_rows: int = 3,
        grid_cols: int = 4,
        process_size: tuple[int, int] = (240, 180),
    ) -> None:
        self.window_frames = max(2, window_frames)
        self.feature_mode = feature_mode
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.process_size = process_size

        self._gmm = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
        self._prev_gray: np.ndarray | None = None
        self._global_flow_buf: deque[np.ndarray] = deque(maxlen=self.window_frames)
        self._grid_flow_buf: list[list[deque[np.ndarray]]] = [
            [deque(maxlen=self.window_frames) for _ in range(grid_cols)] for _ in range(grid_rows)
        ]

        self.scaler = StandardScaler()
        self.classifier = SGDClassifier(loss="log_loss", penalty="l1", alpha=1e-4, max_iter=1000, random_state=42)
        self.is_fitted = False

    def reset(self) -> None:
        self._gmm = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
        self._prev_gray = None
        self._global_flow_buf.clear()
        for row in self._grid_flow_buf:
            for q in row:
                q.clear()

    def step_descriptors(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, list[list[np.ndarray]] | None]:
        """Process one frame and return (global_mcov, grid_mcov) once window_frames are buffered."""
        small = cv2.resize(frame_bgr, self.process_size, interpolation=cv2.INTER_AREA)
        fg_mask = self._gmm.apply(small)
        _, fg_bin = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = gray
            return None, None

        u, v = compute_weighted_lucas_kanade(self._prev_gray, gray)
        self._prev_gray = gray

        self._global_flow_buf.append(extract_roi_feature_samples(u, v, fg_bin, self.feature_mode))
        h, w = u.shape
        gh, gw = max(1, h // self.grid_rows), max(1, w // self.grid_cols)
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                y0, y1 = r * gh, (r + 1) * gh if r < self.grid_rows - 1 else h
                x0, x1 = c * gw, (c + 1) * gw if c < self.grid_cols - 1 else w
                samp = extract_roi_feature_samples(u, v, fg_bin, self.feature_mode, bounds=(y0, y1, x0, x1))
                self._grid_flow_buf[r][c].append(samp)

        if len(self._global_flow_buf) < self.window_frames:
            return None, None

        non_empty_global = [arr for arr in self._global_flow_buf if len(arr) > 0]
        if non_empty_global:
            g_cov = _mcov_vector_from_features(np.vstack(non_empty_global))
        else:
            dim_map = {"F1": 4, "F2": 8, "F3": 14}
            d = dim_map.get(self.feature_mode, 8)
            g_cov = np.zeros(d * (d + 1) // 2, dtype=np.float32)

        grid_covs: list[list[np.ndarray]] = []
        for r in range(self.grid_rows):
            row_covs: list[np.ndarray] = []
            for c in range(self.grid_cols):
                parts = [arr for arr in self._grid_flow_buf[r][c] if len(arr) > 0]
                row_covs.append(_mcov_vector_from_features(np.vstack(parts)) if parts else np.zeros_like(g_cov))
            grid_covs.append(row_covs)

        return g_cov, grid_covs

    def fit(self, X_mcov: np.ndarray, y: np.ndarray) -> Paper2MCOVPipeline:
        X_scaled = self.scaler.fit_transform(X_mcov)
        self.classifier.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def partial_fit(self, X_mcov: np.ndarray, y: np.ndarray) -> Paper2MCOVPipeline:
        """Online SGD update (Section 3.5 of Kumaran & Reddy 2021)."""
        if not self.is_fitted:
            X_scaled = self.scaler.fit_transform(X_mcov)
            self.classifier.partial_fit(X_scaled, y, classes=np.array([0, 1]))
            self.is_fitted = True
        else:
            X_scaled = self.scaler.transform(X_mcov)
            self.classifier.partial_fit(X_scaled, y)
        return self

    def score_descriptor(self, vec: np.ndarray) -> float:
        """Return probability of abnormal motion [0, 1] using SGD Logistic Regression."""
        if not self.is_fitted:
            return 0.0
        x = self.scaler.transform(vec.reshape(1, -1))
        probs = self.classifier.predict_proba(x)[0]
        classes = list(self.classifier.classes_)
        return float(probs[classes.index(1)]) if 1 in classes else float(probs[-1])

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "window_frames": self.window_frames,
            "feature_mode": self.feature_mode,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "process_size": self.process_size,
            "scaler": self.scaler,
            "classifier": self.classifier,
        }
        joblib.dump(payload, out)

    @classmethod
    def load(cls, path: str | Path) -> Paper2MCOVPipeline:
        payload = joblib.load(path)
        obj = cls(
            window_frames=payload["window_frames"],
            feature_mode=payload["feature_mode"],
            grid_rows=payload["grid_rows"],
            grid_cols=payload["grid_cols"],
            process_size=tuple(payload["process_size"]),
        )
        obj.scaler = payload["scaler"]
        obj.classifier = payload["classifier"]
        obj.is_fitted = True
        return obj

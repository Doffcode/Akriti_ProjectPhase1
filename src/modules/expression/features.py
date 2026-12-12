"""Global Haar Wavelet (LA) and Local Gabor Wavelet (4 scales x 5 orientations) feature extractors."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pywt


def preprocess_face(face_img: np.ndarray, size: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Convert face crop to illumination-normalized grayscale float32 in [0, 1]."""
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if face_img.ndim == 3 else face_img
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    equalized = cv2.equalizeHist(resized)
    return equalized.astype(np.float32) / 255.0


def extract_haar_la_features(face_gray_norm: np.ndarray, levels: int = 2) -> np.ndarray:
    """Extract global approximation (LA) sub-band via multi-level 2D Haar Wavelet Transform."""
    coeffs = pywt.wavedec2(face_gray_norm, wavelet="haar", level=levels)
    la = coeffs[0]  # Global approximation sub-band (LA)
    vec = la.reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def build_gabor_bank(
    scales: int = 4,
    orientations: int = 5,
    ksize: int = 15,
    f: float = math.sqrt(2.0),
    k_max: float = math.pi / 2.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct real and imaginary Gabor wavelet kernels across scales and orientations."""
    kernels: list[tuple[np.ndarray, np.ndarray]] = []
    half = ksize // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    sigma = math.pi
    sq_sigma = sigma * sigma

    for s in range(scales):
        k_v = k_max / (f**s)
        for o in range(orientations):
            theta = (math.pi * o) / orientations
            kx = k_v * math.cos(theta)
            ky = k_v * math.sin(theta)
            k_mag_sq = kx * kx + ky * ky
            gauss = np.exp(-k_mag_sq * (x * x + y * y) / (2.0 * sq_sigma))
            pref = k_mag_sq / sq_sigma
            dc_corr = math.exp(-sq_sigma / 2.0)
            phase = kx * x + ky * y
            real_k = pref * gauss * (np.cos(phase) - dc_corr)
            imag_k = pref * gauss * np.sin(phase)
            kernels.append((real_k.astype(np.float32), imag_k.astype(np.float32)))
    return kernels


def extract_gabor_features(
    face_gray_norm: np.ndarray,
    kernels: list[tuple[np.ndarray, np.ndarray]],
    pool_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Convolve face image with Gabor filter bank and pool magnitude responses."""
    feats: list[np.ndarray] = []
    for real_k, imag_k in kernels:
        resp_r = cv2.filter2D(face_gray_norm, cv2.CV_32F, real_k)
        resp_i = cv2.filter2D(face_gray_norm, cv2.CV_32F, imag_k)
        mag = np.sqrt(resp_r * resp_r + resp_i * resp_i)
        pooled = cv2.resize(mag, pool_size, interpolation=cv2.INTER_AREA)
        feats.append(pooled.reshape(-1))
    vec = np.concatenate(feats, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec

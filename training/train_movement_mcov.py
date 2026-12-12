"""Train and evaluate Paper 2 (GMM + Weighted LK Optical Flow + MCOV + SGD Logistic Regression) on real CCTV videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.core.config import PROJECT_ROOT
from src.core.video import VideoSource
from src.modules.movement.mcov import Paper2MCOVPipeline

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def extract_video_mcov_samples(
    video_dir: Path, label: int, feature_mode: str = "F2", max_frames_per_video: int = 180
) -> tuple[list[np.ndarray], list[int]]:
    X: list[np.ndarray] = []
    y: list[int] = []
    if not video_dir.exists():
        return X, y

    for vpath in sorted(video_dir.rglob("*")):
        if not (vpath.is_file() and vpath.suffix.lower() in VIDEO_EXTS):
            continue
        pipe = Paper2MCOVPipeline(feature_mode=feature_mode)
        with VideoSource(str(vpath), target_fps=15.0, max_width=480) as vs:
            for fidx, _, frame in vs.frames():
                if fidx >= max_frames_per_video:
                    break
                g_vec, _ = pipe.step_descriptors(frame)
                if g_vec is not None:
                    X.append(g_vec)
                    y.append(label)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Paper 2 MCOV-LR movement anomaly detector on real CCTV videos")
    parser.add_argument("--data-dir", required=True, help="Root folder containing normal/ and abnormal/ real video subfolders")
    parser.add_argument("--feature-mode", choices=["F1", "F2", "F3"], default="F2")
    parser.add_argument("--out-weights", default="weights/movement_mcov_lr.joblib")
    args = parser.parse_args()

    root = Path(args.data_dir)
    Xn, yn = extract_video_mcov_samples(root / "normal", 0, args.feature_mode)
    Xa, ya = extract_video_mcov_samples(root / "abnormal", 1, args.feature_mode)
    if not Xn or not Xa:
        raise RuntimeError(f"Need both normal/ and abnormal/ real videos in {root} (got normal={len(Xn)}, abnormal={len(Xa)}).")

    X = np.vstack(Xn + Xa)
    y = np.array(yn + ya, dtype=np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    pipe = Paper2MCOVPipeline(feature_mode=args.feature_mode)
    pipe.fit(X_tr, y_tr)

    probs = np.array([pipe.score_descriptor(vec) for vec in X_te])
    preds = (probs >= 0.5).astype(int)
    print(f"Real Video MCOV-{args.feature_mode} Accuracy: {accuracy_score(y_te, preds) * 100:.2f}%")
    print(f"Real Video MCOV-{args.feature_mode} ROC-AUC:  {roc_auc_score(y_te, probs):.4f}")

    out_path = PROJECT_ROOT / args.out_weights
    pipe.save(out_path)
    print(f"Saved Paper 2 MCOV-LR model to {out_path}")


if __name__ == "__main__":
    main()

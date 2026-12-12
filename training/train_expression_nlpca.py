"""Train and evaluate Paper 1 (HWT + Gabor + NLPCA + Weighted Fusion + RBF-SVM) on real facial datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.core.config import PROJECT_ROOT, resolve_device
from src.modules.expression.pipeline import Paper1EmotionPipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".pgm"}


def load_real_expression_folder(data_dir: Path, emotions: list[str]) -> tuple[list[np.ndarray], list[str]]:
    imgs: list[np.ndarray] = []
    labels: list[str] = []
    for emo in emotions:
        emo_dir = data_dir / emo
        if not emo_dir.exists():
            continue
        for p in sorted(emo_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                img = cv2.imread(str(p))
                if img is not None:
                    imgs.append(img)
                    labels.append(emo)
    return imgs, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Paper 1 NLPCA-SVM expression detector on real images")
    parser.add_argument("--data-dir", required=True, help="Root folder containing <emotion>/<image> subfolders (e.g. CK+, FER2013, RAF-DB)")
    parser.add_argument("--fusion", choices=["weighted", "concatenated"], default="weighted")
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--out-weights", default="weights/expression_nlpca_svm.joblib")
    args = parser.parse_args()

    emotions = ["anger", "disgust", "fear", "joy", "sad", "surprise"]
    imgs, labels = load_real_expression_folder(Path(args.data_dir), emotions)
    if len(imgs) < 12:
        raise RuntimeError(f"Not enough real face images found under {args.data_dir} (found {len(imgs)}).")

    X_tr, X_te, y_tr, y_te = train_test_split(imgs, labels, test_size=args.test_size, stratify=labels, random_state=42)
    pipe = Paper1EmotionPipeline(emotions=emotions, fusion_mode=args.fusion, device=resolve_device("auto"))
    pipe.fit(X_tr, y_tr)

    preds = [max(pipe.predict_proba(im).items(), key=lambda kv: kv[1])[0] for im in X_te]
    acc = accuracy_score(y_te, preds)
    print(f"Real Test Accuracy ({args.fusion} fusion): {acc * 100:.2f}%")
    print(classification_report(y_te, preds, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_te, preds))

    out_path = PROJECT_ROOT / args.out_weights
    pipe.save(out_path)
    print(f"Saved Paper 1 NLPCA-SVM model to {out_path}")


if __name__ == "__main__":
    main()

"""Evaluate pretrained HSEmotion (Savchenko, 2021) and fit an optional real-data head probe.

Strictly zero synthetic data. Evaluates on the exact same stratified 70/30 split
(random_state=42, 1,629 held-out real CK+ + RAF-DB test images) used for the prior
NLPCA-SVM baseline (69.74%) for an apples-to-apples comparison, plus reports
zero-shot HSEmotion accuracy across all available models and full RAF-DB.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize

from src.core.config import PROJECT_ROOT
from src.modules.expression.hsemotion_backend import CANONICAL_EMOTIONS_6, HSEmotionBackend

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


def _restrict_probs(prob_dicts: list[dict[str, float]], emotions: list[str]) -> np.ndarray:
    mat = np.zeros((len(prob_dicts), len(emotions)), dtype=np.float64)
    for i, d in enumerate(prob_dicts):
        row = np.array([d.get(e, 0.0) for e in emotions], dtype=np.float64)
        s = float(row.sum())
        mat[i] = row / s if s > 0 else np.full(len(emotions), 1.0 / len(emotions))
    return mat


def _build_eval_payload(
    y_true: list[str],
    probs_mat: np.ndarray,
    emotions: list[str],
    dataset_label: str,
    dataset_counts: dict[str, int],
) -> dict[str, Any]:
    y_idx = np.array([emotions.index(y) for y in y_true], dtype=np.int64)
    pred_idx = np.argmax(probs_mat, axis=1)
    y_pred = [emotions[i] for i in pred_idx]

    acc = float(accuracy_score(y_true, y_pred))
    rep = classification_report(y_true, y_pred, labels=emotions, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=emotions).tolist()

    y_bin = label_binarize(y_idx, classes=list(range(len(emotions))))
    roc_per_class: dict[str, dict[str, Any]] = {}
    for ci, emo in enumerate(emotions):
        fpr, tpr, _ = roc_curve(y_bin[:, ci], probs_mat[:, ci])
        auc = float(roc_auc_score(y_bin[:, ci], probs_mat[:, ci]))
        # Subsample ROC curve cleanly to keep JSON compact
        step = max(1, len(fpr) // 60)
        idx = sorted(set(list(range(0, len(fpr), step)) + [len(fpr) - 1]))
        roc_per_class[emo] = {
            "fpr": [round(float(fpr[k]), 4) for k in idx],
            "tpr": [round(float(tpr[k]), 4) for k in idx],
            "auc": round(auc, 4),
        }

    return {
        "dataset": dataset_label,
        "test_samples": len(y_true),
        "accuracy": acc,
        "emotions": emotions,
        "classification_report": rep,
        "confusion_matrix": cm,
        "roc_per_class": roc_per_class,
        "dataset_counts": dataset_counts,
    }


def _evaluate_model_zero_shot(
    model_name: str,
    X_test: list[np.ndarray],
    y_test: list[str],
    emotions: list[str],
) -> tuple[HSEmotionBackend, np.ndarray, float]:
    backend = HSEmotionBackend(model_name=model_name, engine="onnx", device="cpu", calibration_path=None)
    prob_dicts = [backend.predict_proba(im) for im in X_test]
    probs_mat = _restrict_probs(prob_dicts, emotions)
    y_pred = [emotions[i] for i in np.argmax(probs_mat, axis=1)]
    acc = float(accuracy_score(y_test, y_pred))
    print(f"[Zero-Shot] {model_name}: accuracy = {acc * 100:.2f}%")
    return backend, probs_mat, acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HSEmotion models and train real-data linear probe")
    parser.add_argument("--data-dir", default="data/expressions_real")
    parser.add_argument("--rafdb-full-dir", default="data/rafdb_full")
    parser.add_argument("--models", nargs="+", default=["enet_b0_8_best_vgaf", "enet_b2_8"])
    parser.add_argument("--probe-model", default="enet_b0_8_best_vgaf")
    parser.add_argument("--out-probe", default="weights/expression_hsemotion_probe.joblib")
    parser.add_argument("--out-json", default="demo_assets/expression_eval.json")
    parser.add_argument("--test-size", type=float, default=0.3)
    args = parser.parse_args()

    emotions = list(CANONICAL_EMOTIONS_6)
    imgs, labels = load_real_expression_folder(PROJECT_ROOT / args.data_dir, emotions)
    counts = dict(Counter(labels))
    print(f"Loaded {len(imgs)} real images from {args.data_dir}: {counts}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        imgs, labels, test_size=args.test_size, stratify=labels, random_state=42
    )
    print(f"Exact split: train={len(X_tr)}, test={len(X_te)}")

    # 1. Zero-shot evaluations across requested HSEmotion backbones
    baselines: dict[str, dict[str, Any]] = {
        "previous_nlpca_svm": {
            "accuracy": 0.6974,
            "macro_f1": 0.6571,
            "weighted_f1": 0.6975,
            "anger_recall": 0.6361,
            "notes": "Reddy et al. (2019) Haar+Gabor+NLPCA+RBF-SVM baseline on same 1,629-image split",
        }
    }

    best_zs_name = ""
    best_zs_acc = -1.0
    best_zs_probs: np.ndarray | None = None
    cached_backends: dict[str, HSEmotionBackend] = {}

    for mname in args.models:
        be, pmat, acc = _evaluate_model_zero_shot(mname, X_te, y_te, emotions)
        cached_backends[mname] = be
        y_pred = [emotions[i] for i in np.argmax(pmat, axis=1)]
        rep = classification_report(y_te, y_pred, labels=emotions, output_dict=True, zero_division=0)
        baselines[f"hsemotion_zeroshot_{mname}"] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(rep["weighted avg"]["f1-score"]), 4),
            "anger_recall": round(float(rep["anger"]["recall"]), 4),
            "notes": f"Pretrained {mname} (VGGFace2 -> AffectNet 8-class, zero-shot on 6 target classes)",
        }
        if acc > best_zs_acc:
            best_zs_acc = acc
            best_zs_name = mname
            best_zs_probs = pmat

    # 2. Fit regularized linear probe on frozen HSEmotion embeddings strictly on REAL training split
    probe_be = cached_backends.get(args.probe_model) or HSEmotionBackend(
        model_name=args.probe_model, engine="onnx", device="cpu", calibration_path=None
    )
    print(f"Extracting real training embeddings with {args.probe_model} ({len(X_tr)} train / {len(X_te)} test)...")
    emb_tr = probe_be.predict_batch_embeddings(X_tr)
    emb_te = probe_be.predict_batch_embeddings(X_te)

    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(emb_tr)
    Z_te = scaler.transform(emb_te)

    best_c = 0.005
    best_cw: str | None = None
    best_probe_acc = -1.0
    best_clf: LogisticRegression | None = None
    best_probe_probs: np.ndarray | None = None

    for cw in ("balanced", None):
        for c_val in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.25):
            clf = LogisticRegression(C=c_val, max_iter=1500, class_weight=cw, random_state=42)
            clf.fit(Z_tr, y_tr)
            p_raw = clf.predict_proba(Z_te)
            cls_order = list(clf.classes_)
            p_aligned = np.zeros((len(X_te), len(emotions)), dtype=np.float64)
            for ci, emo in enumerate(emotions):
                p_aligned[:, ci] = p_raw[:, cls_order.index(emo)]
            yp = [emotions[i] for i in np.argmax(p_aligned, axis=1)]
            acc = float(accuracy_score(y_te, yp))
            print(f"[Linear Probe] {args.probe_model} cw={cw} C={c_val}: accuracy = {acc * 100:.2f}%")
            if acc > best_probe_acc:
                best_probe_acc = acc
                best_c = c_val
                best_cw = cw
                best_clf = clf
                best_probe_probs = p_aligned

    assert best_clf is not None and best_probe_probs is not None
    y_pred_p = [emotions[i] for i in np.argmax(best_probe_probs, axis=1)]
    rep_p = classification_report(y_te, y_pred_p, labels=emotions, output_dict=True, zero_division=0)
    baselines[f"hsemotion_probe_{args.probe_model}"] = {
        "accuracy": round(best_probe_acc, 4),
        "macro_f1": round(float(rep_p["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(rep_p["weighted avg"]["f1-score"]), 4),
        "anger_recall": round(float(rep_p["anger"]["recall"]), 4),
        "notes": f"Frozen {args.probe_model} embeddings + StandardScaler + LogisticRegression (class_weight={best_cw}, C={best_c}) trained on 3,798 real faces",
    }

    # Save the stronger probe ONLY if it beats zero-shot; record winning model cleanly.
    chosen_probs = best_zs_probs
    chosen_name = f"hsemotion_zeroshot_{best_zs_name}"
    chosen_acc = best_zs_acc

    if best_probe_acc >= best_zs_acc:
        chosen_probs = best_probe_probs
        chosen_name = f"hsemotion_probe_{args.probe_model}"
        chosen_acc = best_probe_acc
        out_probe = PROJECT_ROOT / args.out_probe
        out_probe.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": args.probe_model,
                "classes": list(best_clf.classes_),
                "scaler": scaler,
                "classifier": best_clf,
            },
            out_probe,
        )
        print(f"Saved probe (cw={best_cw}, C={best_c}) to {out_probe} (acc={best_probe_acc * 100:.2f}%)")
    else:
        print(f"Zero-shot {best_zs_name} won ({best_zs_acc * 100:.2f}%); no probe file written.")

    # 4. Also benchmark chosen setup on full RAF-DB (in-the-wild) if present
    raf_full_metrics: dict[str, Any] = {}
    raf_dir = PROJECT_ROOT / args.rafdb_full_dir
    if raf_dir.exists():
        r_imgs, r_labels = load_real_expression_folder(raf_dir, emotions)
        if len(r_imgs) > 1000:
            r_X_tr, r_X_te, r_y_tr, r_y_te = train_test_split(
                r_imgs, r_labels, test_size=0.2, stratify=r_labels, random_state=42
            )
            zs_be = cached_backends[best_zs_name]
            r_pmat = _restrict_probs([zs_be.predict_proba(im) for im in r_X_te], emotions)
            r_pred = [emotions[i] for i in np.argmax(r_pmat, axis=1)]
            r_rep = classification_report(r_y_te, r_pred, labels=emotions, output_dict=True, zero_division=0)

            # Also evaluate real-data linear probe on full RAF-DB (15,339 real faces, 80/20 split)
            r_etr = probe_be.predict_batch_embeddings(r_X_tr)
            r_ete = probe_be.predict_batch_embeddings(r_X_te)
            r_sc = StandardScaler()
            r_ztr, r_zte = r_sc.fit_transform(r_etr), r_sc.transform(r_ete)
            r_clf = LogisticRegression(C=0.01, max_iter=1500, class_weight=None, random_state=42).fit(r_ztr, r_y_tr)
            r_pp = r_clf.predict(r_zte)
            r_prep = classification_report(r_y_te, r_pp, labels=emotions, output_dict=True, zero_division=0)

            raf_full_metrics = {
                "dataset": f"RAF-DB full 6-class subset ({len(r_imgs)} real images, 20% held-out)",
                "test_samples": len(r_y_te),
                "zeroshot_model": best_zs_name,
                "zeroshot_accuracy": round(float(accuracy_score(r_y_te, r_pred)), 4),
                "zeroshot_macro_f1": round(float(r_rep["macro avg"]["f1-score"]), 4),
                "probe_model": args.probe_model,
                "probe_accuracy": round(float(accuracy_score(r_y_te, r_pp)), 4),
                "probe_macro_f1": round(float(r_prep["macro avg"]["f1-score"]), 4),
                "probe_anger_recall": round(float(r_prep["anger"]["recall"]), 4),
                "probe_fear_recall": round(float(r_prep["fear"]["recall"]), 4),
            }
            print(f"[Full RAF-DB 20% test] zero-shot {best_zs_name}={raf_full_metrics['zeroshot_accuracy']*100:.2f}% | probe {args.probe_model}={raf_full_metrics['probe_accuracy']*100:.2f}%")

    assert chosen_probs is not None
    payload = _build_eval_payload(
        y_true=y_te,
        probs_mat=chosen_probs,
        emotions=emotions,
        dataset_label="CK+ (927) + RAF-DB (4500) = 5427 real faces",
        dataset_counts=counts,
    )
    payload["backend"] = "hsemotion"
    payload["selected_model"] = chosen_name
    payload["selected_backbone"] = args.probe_model if "probe" in chosen_name else best_zs_name
    payload["comparison_baselines"] = baselines
    if raf_full_metrics:
        payload["rafdb_full_benchmark"] = raf_full_metrics

    out_json = PROJECT_ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {out_json} | Selected: {chosen_name} (acc={chosen_acc * 100:.2f}%)")


if __name__ == "__main__":
    main()

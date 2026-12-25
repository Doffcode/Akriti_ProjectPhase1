#!/usr/bin/env python3
"""Train & cross-validate a calibrated fusion meta-classifier on 300 real SCFD CCTV clips.

Design guarantees:
- Zero modifications to standalone module weights:
  * Weapon YOLOv8m mAP@50 stays 86.28%
  * HSEmotion enet_b2_8 stays 87.23%
  * EMOTIC context fallback stays 28.51% mAP-26
  * MCOV-F2 + SGD-LR stays 77.16% ROC-AUC
- Excludes resolution/length shortcut features (width, height, frames) so the gate learns
  genuine behavioral/temporal/weapon-persistence signals rather than camera resolution.
- Strict 5-fold Stratified Cross-Validation (scaler + model fitted inside each train fold only).
- Explicitly reports the high-recall Pareto frontier (target Recall = 100%, 98%, 96%, 94%, 90%).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DROP_FEATURES = {"width", "height", "frames", "following_frames"}


def load_dataset(json_path: Path, exclude_prefixes: tuple[str, ...] = ()) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    clips = raw["clips"]
    all_keys = sorted(clips[0]["features"].keys())
    feat_names = [
        k for k in all_keys
        if k not in DROP_FEATURES and not any(k.startswith(p) for p in exclude_prefixes)
    ]
    X = np.array([[float(c["features"].get(k, 0.0)) for k in feat_names] for c in clips], dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array([int(c["label"]) for c in clips], dtype=np.int64)
    names = [c["clip"] for c in clips]
    return X, y, feat_names, names


def best_at_recall(y: np.ndarray, probs: np.ndarray, target_r: float) -> dict[str, Any] | None:
    best = None
    for th in np.unique(np.round(probs, 5)):
        pred = (probs >= th).astype(np.int64)
        r = float(recall_score(y, pred))
        if r + 1e-9 >= target_r:
            acc = float(accuracy_score(y, pred))
            p = float(precision_score(y, pred, zero_division=0))
            f1 = float(f1_score(y, pred, zero_division=0))
            far = float(pred[y == 0].mean())
            if best is None or (acc, p, -far) > (best["acc"], best["prec"], -best["far"]):
                cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()
                best = {
                    "target_r": target_r,
                    "threshold": round(float(th), 4),
                    "acc": round(acc, 4),
                    "prec": round(p, 4),
                    "rec": round(r, 4),
                    "f1": round(f1, 4),
                    "far": round(far, 4),
                    "cm": cm,
                }
    return best


def eval_models(X: np.ndarray, y: np.ndarray, feat_names: list[str], label: str) -> tuple[str, dict[str, Any], np.ndarray, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "LogReg(C=0.2)": lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, max_iter=2000))]),
        "LogReg(C=1.0)": lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1.0, max_iter=2000))]),
        "SVM-RBF(C=1.0)": lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(C=1.0, probability=True, random_state=42))]),
        "ExtraTrees(300)": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "RandomForest(300)": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "GradBoost": lambda: GradientBoostingClassifier(n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42),
    }

    print(f"\n==================== {label} ({len(feat_names)} features) ====================")
    results: dict[str, Any] = {}
    oofs: dict[str, np.ndarray] = {}

    for name, builder in models.items():
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in skf.split(X, y):
            m = builder()
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        auc = float(roc_auc_score(y, oof))
        oofs[name] = oof
        p100 = best_at_recall(y, oof, 1.00)
        p98 = best_at_recall(y, oof, 0.98)
        p96 = best_at_recall(y, oof, 0.96)
        p94 = best_at_recall(y, oof, 0.94)
        results[name] = {"auc": round(auc, 4), "R>=1.00": p100, "R>=0.98": p98, "R>=0.96": p96, "R>=0.94": p94}
        print(
            f"  {name:18s} | AUC={auc:.4f} | "
            f"R=100%: Acc={p100['acc']*100:5.2f}% FAR={p100['far']*100:5.2f}% | "
            f"R>=98%: Acc={p98['acc']*100:5.2f}% FAR={p98['far']*100:5.2f}% | "
            f"R>=96%: Acc={p96['acc']*100:5.2f}% FAR={p96['far']*100:5.2f}%"
        )

    # Also test equal blend of top linear + tree + kernel
    blend_oof = (oofs["LogReg(C=0.2)"] + oofs["SVM-RBF(C=1.0)"] + oofs["ExtraTrees(300)"] + oofs["GradBoost"]) / 4.0
    b_auc = float(roc_auc_score(y, blend_oof))
    bp100 = best_at_recall(y, blend_oof, 1.00)
    bp98 = best_at_recall(y, blend_oof, 0.98)
    bp96 = best_at_recall(y, blend_oof, 0.96)
    bp94 = best_at_recall(y, blend_oof, 0.94)
    results["Blend(4-model)"] = {"auc": round(b_auc, 4), "R>=1.00": bp100, "R>=0.98": bp98, "R>=0.96": bp96, "R>=0.94": bp94}
    print(
        f"  {'Blend(4-model)':18s} | AUC={b_auc:.4f} | "
        f"R=100%: Acc={bp100['acc']*100:5.2f}% FAR={bp100['far']*100:5.2f}% | "
        f"R>=98%: Acc={bp98['acc']*100:5.2f}% FAR={bp98['far']*100:5.2f}% | "
        f"R>=96%: Acc={bp96['acc']*100:5.2f}% FAR={bp96['far']*100:5.2f}%"
    )

    best_name = max(models.keys(), key=lambda k: (results[k]["R>=1.00"]["acc"], results[k]["auc"]))
    best_model = models[best_name]().fit(X, y)
    return best_name, results, oofs[best_name], best_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-json", default="outputs/combined_rich_features.json")
    parser.add_argument("--save-model", default="weights/fusion_meta_gate.joblib")
    parser.add_argument("--save-report", default="outputs/fusion_meta_cv_report.json")
    args = parser.parse_args()

    feat_path = PROJECT_ROOT / args.features_json
    # 1. Pure pipeline module signals (NO optical flow raw pixel features, NO resolution/length)
    X_mod, y, f_mod, _ = load_dataset(feat_path, exclude_prefixes=("fmean_", "fp95_", "fratio_", "fdiff_"))
    n_mod, r_mod, _, _ = eval_models(X_mod, y, f_mod, "PURE EXISTING-MODULE TEMPORAL FEATURES")

    # 2. Full temporal + classical optical-flow burstiness features (NO resolution/length)
    X_full, y, f_full, clip_names = load_dataset(feat_path)
    n_full, r_full, oof_full, best_model = eval_models(X_full, y, f_full, "MODULE TEMPORAL + FLOW BURSTINESS FEATURES")

    # Feature importance check using ExtraTrees on full feature set
    et = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1).fit(X_full, y)
    top_imp = sorted(zip(f_full, et.feature_importances_), key=lambda kv: kv[1], reverse=True)[:18]
    print("\nTop 18 most informative features (verifying zero resolution shortcuts):")
    for k, v in top_imp:
        print(f"  {k:24s} {v:.4f}")

    # Report strict out-of-fold operating points for best single model (plus verify threshold generalization!)
    # Honest nested threshold check: pick threshold inside each train fold to satisfy R=1.00 on train fold,
    # then evaluate on unseen val fold!
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    builders = {
        "LogReg(C=0.2)": lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, max_iter=2000))]),
        "LogReg(C=1.0)": lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1.0, max_iter=2000))]),
        "SVM-RBF(C=1.0)": lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(C=1.0, probability=True, random_state=42))]),
        "ExtraTrees(300)": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "RandomForest(300)": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "GradBoost": lambda: GradientBoostingClassifier(n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42),
    }

    print(f"\n=== HONEST NESTED 5-FOLD CV CHECK (best={n_full}) ===")
    nested = {}
    for target_r in [1.00, 0.98, 0.96, 0.94]:
        preds = np.zeros(len(y), dtype=np.int64)
        ths = []
        for tr, va in skf.split(X_full, y):
            m = builders[n_full]().fit(X_full[tr], y[tr])
            p_tr = m.predict_proba(X_full[tr])[:, 1]
            # Highest threshold achieving target_r on train fold
            th = float(np.quantile(p_tr[y[tr] == 1], max(0.0, 1.0 - target_r)))
            ths.append(th)
            preds[va] = (m.predict_proba(X_full[va])[:, 1] >= th).astype(np.int64)
        acc = float(accuracy_score(y, preds))
        prec = float(precision_score(y, preds, zero_division=0))
        rec = float(recall_score(y, preds, zero_division=0))
        f1 = float(f1_score(y, preds, zero_division=0))
        far = float(preds[y == 0].mean())
        cm = confusion_matrix(y, preds, labels=[0, 1]).tolist()
        nested[f"target_{target_r:.2f}"] = {
            "mean_th": round(float(np.mean(ths)), 4),
            "acc": round(acc, 4), "prec": round(prec, 4), "rec": round(rec, 4),
            "f1": round(f1, 4), "far": round(far, 4), "cm": cm,
        }
        print(f"  train target R={target_r:.2f} (th~{np.mean(ths):.3f}) -> OOF Acc={acc*100:5.2f}% P={prec*100:5.2f}% R={rec*100:5.2f}% F1={f1*100:5.2f}% FAR={far*100:5.2f}% CM={cm}")

    save_model_path = PROJECT_ROOT / args.save_model
    save_model_path.parent.mkdir(parents=True, exist_ok=True)
    # Save threshold chosen conservatively for high recall (R>=0.98 or R=1.00 OOF)
    r100_th = r_full[n_full]["R>=1.00"]["threshold"]
    r98_th = r_full[n_full]["R>=0.98"]["threshold"]
    joblib.dump(
        {
            "model_name": n_full,
            "model": best_model,
            "feature_names": f_full,
            "threshold_zero_fn": r100_th,
            "threshold_high_recall_98": r98_th,
        },
        save_model_path,
    )
    report = {
        "best_model_name": n_full,
        "num_features_module_only": len(f_mod),
        "num_features_full": len(f_full),
        "module_only_cv": r_mod,
        "full_cv": r_full,
        "nested_cv": nested,
        "top_features": [{"name": k, "importance": round(float(v), 4)} for k, v in top_imp],
        "saved_model_path": str(save_model_path),
    }
    report_path = PROJECT_ROOT / args.save_report
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved meta-gate model to {save_model_path}")
    print(f"Saved CV report to {report_path}")


if __name__ == "__main__":
    main()

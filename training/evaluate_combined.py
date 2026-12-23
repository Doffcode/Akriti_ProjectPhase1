"""Evaluate the full integrated SurveillancePipeline (Weapon + Expression + Movement + Fusion) on real CCTV clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from src.core.config import PROJECT_ROOT, load_config
from src.core.video import VideoSource
from src.fusion import SurveillancePipeline

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def evaluate_clip(pipeline: SurveillancePipeline, clip_path: Path, target_fps: float, max_w: int) -> dict[str, Any]:
    """Run integrated SurveillancePipeline over one real video clip and aggregate clip-level threat signals."""
    pipeline.reset()
    peak_score = 0.0
    p95_scores: list[float] = []
    peak_level = "NONE"
    categories: set[str] = set()
    weapons_seen: set[str] = set()
    mcov_peak = 0.0
    violence_hits = 0
    following_hits = 0
    aggression_hits = 0
    distress_hits = 0
    expr_backends: dict[str, int] = {}
    frames_processed = 0

    with VideoSource(str(clip_path), target_fps=target_fps, max_width=max_w) as vs:
        for fidx, ts, frame in vs.frames():
            res, _ = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)
            frames_processed += 1
            p95_scores.append(res.threat_score)
            if res.threat_score > peak_score:
                peak_score = res.threat_score
                peak_level = res.threat_level.value
            for w in res.weapons:
                weapons_seen.add(f"{w.state.value}:{w.label}")
            mcov_peak = max(mcov_peak, res.movement.mcov_global_score)
            if res.movement.violence_events:
                violence_hits += 1
            if res.movement.following_events:
                following_hits += 1
            for ex in res.expressions:
                expr_backends[ex.backend_used] = expr_backends.get(ex.backend_used, 0) + 1
                if ex.quality_ok and ex.aggression_score >= 0.42:
                    aggression_hits += 1
                if ex.quality_ok and ex.distress_score >= 0.42:
                    distress_hits += 1
            if res.incident:
                categories.update(res.incident.categories)

    top_k_mean = float(np.mean(sorted(p95_scores, reverse=True)[: max(1, min(5, len(p95_scores)))])) if p95_scores else 0.0
    return {
        "clip": clip_path.name,
        "frames": frames_processed,
        "peak_score": round(peak_score, 4),
        "top5_mean_score": round(top_k_mean, 4),
        "peak_level": peak_level,
        "mcov_peak": round(mcov_peak, 4),
        "weapons_seen": sorted(weapons_seen),
        "violence_frames": violence_hits,
        "following_frames": following_hits,
        "aggression_frames": aggression_hits,
        "distress_frames": distress_hits,
        "expr_backends": expr_backends,
        "categories": sorted(categories),
    }


def compute_summary(records: list[dict[str, Any]], threshold: float = 0.40) -> dict[str, Any]:
    y_true = np.array([int(r["label"]) for r in records], dtype=np.int64)
    y_score = np.array([float(r["peak_score"]) for r in records], dtype=np.float64)
    y_pred = (y_score >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    far = float(fp / max(1, tn + fp))

    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else 0.0
    eer = 0.0
    rd_eer = 0.0
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        rd_eer = float(tpr[idx])

    report = classification_report(y_true, y_pred, target_names=["normal", "threat"], output_dict=True, zero_division=0)

    # Module-level trigger breakdown across normal vs threat clips
    def _rates(subset: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(subset))
        return {
            "weapon_any_rate": round(sum(1 for r in subset if r["weapons_seen"]) / n, 4),
            "mcov_high_rate": round(sum(1 for r in subset if r["mcov_peak"] >= 0.62) / n, 4),
            "pose_violence_rate": round(sum(1 for r in subset if r["violence_frames"] > 0) / n, 4),
            "following_rate": round(sum(1 for r in subset if r["following_frames"] > 0) / n, 4),
            "expression_agg_rate": round(sum(1 for r in subset if r["aggression_frames"] > 0) / n, 4),
            "expression_distress_rate": round(sum(1 for r in subset if r["distress_frames"] > 0) / n, 4),
        }

    # Top-5 persistent score and multi-signal composite (reduces single-frame ROI weapon saturation)
    y_top5 = np.array([float(r.get("top5_mean_score", r["peak_score"])) for r in records], dtype=np.float64)
    y_mcov = np.array([float(r.get("mcov_peak", 0.0)) for r in records], dtype=np.float64)
    y_viol = np.array([int(r.get("violence_frames", 0)) for r in records], dtype=np.float64)
    y_comp = 0.30 * y_top5 + 0.40 * y_mcov + 0.30 * np.clip(y_viol / 8.0, 0.0, 1.0)

    top5_auc = float(roc_auc_score(y_true, y_top5)) if len(np.unique(y_true)) == 2 else 0.0
    comp_auc = float(roc_auc_score(y_true, y_comp)) if len(np.unique(y_true)) == 2 else 0.0

    def _rule_metrics(mask: np.ndarray) -> dict[str, Any]:
        yp = mask.astype(np.int64)
        p_r, r_r, f_r, _ = precision_recall_fscore_support(y_true, yp, average="binary", pos_label=1, zero_division=0)
        c_m = confusion_matrix(y_true, yp, labels=[0, 1]).tolist()
        tn_r, fp_r, fn_r, tp_r = c_m[0][0], c_m[0][1], c_m[1][0], c_m[1][1]
        return {
            "accuracy": round(float(accuracy_score(y_true, yp)), 4),
            "precision_threat": round(float(p_r), 4),
            "recall_threat": round(float(r_r), 4),
            "f1_threat": round(float(f_r), 4),
            "false_alarm_rate": round(float(fp_r / max(1, tn_r + fp_r)), 4),
            "confusion_matrix": c_m,
        }

    total_backends: dict[str, int] = {}
    for r in records:
        for bk, cnt in r.get("expr_backends", {}).items():
            total_backends[bk] = total_backends.get(bk, 0) + int(cnt)

    return {
        "total_clips": len(records),
        "threshold": threshold,
        "accuracy": round(acc, 4),
        "precision_threat": round(float(prec), 4),
        "recall_threat": round(float(rec), 4),
        "f1_threat": round(float(f1), 4),
        "false_alarm_rate": round(far, 4),
        "roc_auc": round(auc, 4),
        "top5_roc_auc": round(top5_auc, 4),
        "composite_roc_auc": round(comp_auc, 4),
        "eer": round(eer, 4),
        "rd_at_eer": round(rd_eer, 4),
        "confusion_matrix_labels": ["normal", "threat"],
        "confusion_matrix": cm,
        "classification_report": report,
        "trigger_rates_normal": _rates([r for r in records if r["label"] == 0]),
        "trigger_rates_threat": _rates([r for r in records if r["label"] == 1]),
        "expr_backend_counts": total_backends,
        "persistence_operating_points": {
            "recall_priority_mcov075_or_viol4": _rule_metrics((y_mcov >= 0.75) | (y_viol >= 4)),
            "high_recall_top5_085_and_mcov065": _rule_metrics((y_top5 >= 0.85) & (y_mcov >= 0.65)),
            "balanced_mcov060_and_viol1": _rule_metrics((y_mcov >= 0.60) & (y_viol >= 1)),
            "precision_balanced_mcov070_and_viol2": _rule_metrics((y_mcov >= 0.70) & (y_viol >= 2)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined end-to-end SurveillancePipeline benchmark on real CCTV videos")
    parser.add_argument("--data-dir", default="data/movement_real", help="Root dir with normal/ and abnormal/ videos")
    parser.add_argument("--threshold", type=float, default=0.40, help="Threat score threshold (0.40 = MEDIUM+)")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--out-json", default="outputs/combined_benchmark.json")
    parser.add_argument("--merge-jsons", nargs="*", default=None, help="Merge shard JSON files and compute combined summary")
    args = parser.parse_args()

    out_path = PROJECT_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.merge_jsons:
        merged: list[dict[str, Any]] = []
        for jp in args.merge_jsons:
            data = json.loads(Path(jp).read_text(encoding="utf-8"))
            merged.extend(data.get("clips", []))
        summary = compute_summary(merged, threshold=args.threshold)
        payload = {"summary": summary, "clips": merged}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    cfg = load_config(overrides={"system": {"save_evidence": False}})
    pipeline = SurveillancePipeline(cfg)
    target_fps = float(cfg.get("system", {}).get("target_fps", 15))
    max_w = int(cfg.get("system", {}).get("max_frame_width", 1280))

    root = Path(args.data_dir)
    all_items: list[tuple[Path, int]] = []
    for sub, lbl in (("normal", 0), ("abnormal", 1)):
        d = root / sub
        if d.exists():
            clips = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
            all_items.extend((p, lbl) for p in clips)

    if args.max_clips is not None:
        all_items = all_items[: args.max_clips]
    shard_items = [item for idx, item in enumerate(all_items) if idx % args.num_shards == args.shard_idx]

    records: list[dict[str, Any]] = []
    for idx, (clip_path, lbl) in enumerate(shard_items):
        rec = evaluate_clip(pipeline, clip_path, target_fps=target_fps, max_w=max_w)
        rec["label"] = lbl
        records.append(rec)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(shard_items):
            print(f"[shard {args.shard_idx}/{args.num_shards}] {idx + 1}/{len(shard_items)} clips evaluated")

    summary = compute_summary(records, threshold=args.threshold) if args.num_shards == 1 else {}
    out_path.write_text(json.dumps({"summary": summary, "clips": records}, indent=2), encoding="utf-8")
    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

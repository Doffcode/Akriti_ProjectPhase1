#!/usr/bin/env python3
"""Extract rich per-clip temporal & cross-module features from the 300 real SCFD CCTV clips.

Leaves all standalone module weights untouched (weapon mAP@50 = 86.28%, HSEmotion = 87.23%,
EMOTIC mAP-26 = 28.51%, MCOV-LR AUC = 77.16%). Saves cached features for honest 5-fold CV
fusion/meta-classifier calibration under strict high-recall (0-FN / Recall=100%) constraints.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.config import PROJECT_ROOT, load_config
from src.core.schemas import WeaponState
from src.core.video import VideoSource
from src.fusion import SurveillancePipeline

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def _max_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        if f:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _safe_stats(vals: list[float], prefix: str) -> dict[str, float]:
    if not vals:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_p50": 0.0,
            f"{prefix}_p75": 0.0,
            f"{prefix}_p90": 0.0,
            f"{prefix}_max": 0.0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_p50": float(np.percentile(arr, 50)),
        f"{prefix}_p75": float(np.percentile(arr, 75)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
        f"{prefix}_max": float(arr.max()),
    }


def extract_clip_features(
    pipeline: SurveillancePipeline,
    clip_path: Path,
    target_fps: float,
    max_w: int,
) -> dict[str, Any]:
    pipeline.reset()

    threat_scores: list[float] = []
    mcov_scores: list[float] = []
    viol_scores: list[float] = []
    agg_scores: list[float] = []
    dist_scores: list[float] = []
    persons_counts: list[float] = []
    wpn_max_confs: list[float] = []
    wpn_counts: list[float] = []
    flow_means: list[float] = []
    flow_p95s: list[float] = []
    flow_ratios: list[float] = []
    frame_diffs: list[float] = []

    wpn_present_frames = 0
    wpn_inuse_frames = 0
    wpn_partocc_frames = 0
    wpn_concealed_frames = 0
    wpn_gt50_frames = 0
    wpn_gt70_frames = 0
    wpn_gun_frames = 0
    wpn_knife_frames = 0
    wpn_blunt_frames = 0
    hse_count = 0
    emo_count = 0
    agg_gt42_frames = 0
    agg_gt55_frames = 0
    following_frames = 0
    corroborated_frames = 0

    prev_gray = None
    inuse_flags: list[bool] = []
    viol_flags: list[bool] = []
    mcov50_flags: list[bool] = []
    mcov65_flags: list[bool] = []
    sc58_flags: list[bool] = []

    w_px = h_px = 0
    with VideoSource(str(clip_path), target_fps=target_fps, max_width=max_w) as vs:
        for fidx, ts, frame in vs.frames():
            if fidx == 0:
                h_px, w_px = frame.shape[:2]
            res, _ = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)

            threat_scores.append(float(res.threat_score))
            mc = float(res.movement.mcov_global_score)
            mcov_scores.append(mc)
            persons_counts.append(float(res.persons_count))

            # Classical optical-flow burstiness & frame-diff on downscaled grayscale (fast, pure real pixels)
            g = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = cv2.absdiff(g, prev_gray).astype(np.float32)
                frame_diffs.append(float(diff.mean()))
                flow = cv2.calcOpticalFlowFarneback(prev_gray, g, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                fm = float(mag.mean())
                fp95 = float(np.percentile(mag, 95))
                flow_means.append(fm)
                flow_p95s.append(fp95)
                flow_ratios.append(fp95 / max(0.05, fm))
            prev_gray = g

            # Weapons
            wpn_counts.append(float(len(res.weapons)))
            max_c = max((float(w.conf) for w in res.weapons), default=0.0)
            wpn_max_confs.append(max_c)
            has_present = any(w.state == WeaponState.WEAPON_PRESENT for w in res.weapons)
            has_inuse = any(w.state == WeaponState.WEAPON_IN_USE for w in res.weapons)
            has_part = any(w.state == WeaponState.WEAPON_PARTIALLY_OCCLUDED for w in res.weapons)
            has_conc = any(w.state == WeaponState.SUSPECTED_CONCEALED_WEAPON for w in res.weapons)
            if has_present:
                wpn_present_frames += 1
            if has_inuse:
                wpn_inuse_frames += 1
            if has_part:
                wpn_partocc_frames += 1
            if has_conc:
                wpn_concealed_frames += 1
            if max_c >= 0.50:
                wpn_gt50_frames += 1
            if max_c >= 0.70:
                wpn_gt70_frames += 1
            if any(w.label == "gun" for w in res.weapons):
                wpn_gun_frames += 1
            if any(w.label == "knife" for w in res.weapons):
                wpn_knife_frames += 1
            if any(w.label == "blunt_object" for w in res.weapons):
                wpn_blunt_frames += 1

            # Movement / violence
            v_events = res.movement.violence_events
            has_v = len(v_events) > 0
            v_max = max((float(v.score) for v in v_events), default=0.0)
            viol_scores.append(v_max)
            if res.movement.following_events:
                following_frames += 1

            # Affect
            f_agg = 0.0
            f_dist = 0.0
            for ex in res.expressions:
                if ex.backend_used == "hsemotion":
                    hse_count += 1
                else:
                    emo_count += 1
                if ex.quality_ok:
                    f_agg = max(f_agg, float(ex.aggression_score))
                    f_dist = max(f_dist, float(ex.distress_score))
            agg_scores.append(f_agg)
            dist_scores.append(f_dist)
            if f_agg >= 0.42:
                agg_gt42_frames += 1
            if f_agg >= 0.55:
                agg_gt55_frames += 1

            inuse_flags.append(has_inuse)
            viol_flags.append(has_v)
            mcov50_flags.append(mc >= 0.50)
            mcov65_flags.append(mc >= 0.65)
            sc58_flags.append(res.threat_score >= 0.58)
            if (has_inuse or max_c >= 0.50) and (mc >= 0.55 or has_v or f_agg >= 0.42):
                corroborated_frames += 1

    n = max(1, len(threat_scores))
    s_desc = sorted(threat_scores, reverse=True)
    m_desc = sorted(mcov_scores, reverse=True)
    feats: dict[str, float] = {}
    feats.update(_safe_stats(threat_scores, "score"))
    feats.update(_safe_stats(mcov_scores, "mcov"))
    feats.update(_safe_stats(viol_scores, "viol"))
    feats.update(_safe_stats(agg_scores, "agg"))
    feats.update(_safe_stats(dist_scores, "dist"))
    feats.update(_safe_stats(persons_counts, "ppl"))
    feats.update(_safe_stats(wpn_max_confs, "wconf"))
    feats.update(_safe_stats(wpn_counts, "wcnt"))
    feats.update(_safe_stats(flow_means, "fmean"))
    feats.update(_safe_stats(flow_p95s, "fp95"))
    feats.update(_safe_stats(flow_ratios, "fratio"))
    feats.update(_safe_stats(frame_diffs, "fdiff"))

    feats.update({
        "frames": float(n),
        "width": float(w_px),
        "height": float(h_px),
        "score_top3": float(np.mean(s_desc[: min(3, len(s_desc))])) if s_desc else 0.0,
        "score_top5": float(np.mean(s_desc[: min(5, len(s_desc))])) if s_desc else 0.0,
        "score_frac_gt58": sum(1 for x in threat_scores if x >= 0.58) / n,
        "score_frac_gt78": sum(1 for x in threat_scores if x >= 0.78) / n,
        "score_max_run_gt58": float(_max_run(sc58_flags)),
        "mcov_top5": float(np.mean(m_desc[: min(5, len(m_desc))])) if m_desc else 0.0,
        "mcov_frac_gt50": sum(mcov50_flags) / n,
        "mcov_frac_gt65": sum(mcov65_flags) / n,
        "mcov_frac_gt75": sum(1 for x in mcov_scores if x >= 0.75) / n,
        "mcov_max_run_gt50": float(_max_run(mcov50_flags)),
        "mcov_max_run_gt65": float(_max_run(mcov65_flags)),
        "viol_frames": float(sum(viol_flags)),
        "viol_frac": sum(viol_flags) / n,
        "viol_max_run": float(_max_run(viol_flags)),
        "any_person_frac": sum(1 for x in persons_counts if x > 0) / n,
        "multi_person_frac": sum(1 for x in persons_counts if x >= 2) / n,
        "wpn_present_frac": wpn_present_frames / n,
        "wpn_inuse_frac": wpn_inuse_frames / n,
        "wpn_inuse_max_run": float(_max_run(inuse_flags)),
        "wpn_partocc_frac": wpn_partocc_frames / n,
        "wpn_concealed_frac": wpn_concealed_frames / n,
        "wpn_gt50_frac": wpn_gt50_frames / n,
        "wpn_gt70_frac": wpn_gt70_frames / n,
        "wpn_gun_frac": wpn_gun_frames / n,
        "wpn_knife_frac": wpn_knife_frames / n,
        "wpn_blunt_frac": wpn_blunt_frames / n,
        "agg_gt42_frac": agg_gt42_frames / n,
        "agg_gt55_frac": agg_gt55_frames / n,
        "hse_per_frame": hse_count / n,
        "emo_per_frame": emo_count / n,
        "emo_share": emo_count / max(1, hse_count + emo_count),
        "following_frames": float(following_frames),
        "corroborated_frac": corroborated_frames / n,
        "interact_mcov_viol": float(max(mcov_scores)) * (sum(viol_flags) / n),
        "interact_mcov_agg": float(np.mean(mcov_scores)) * (agg_gt42_frames / n),
    })
    return {"clip": clip_path.name, "features": feats}


def main() -> None:
    t0 = time.time()
    cfg = load_config(overrides={"system": {"save_evidence": False}})
    pipeline = SurveillancePipeline(cfg)
    target_fps = float(cfg.get("system", {}).get("target_fps", 15))
    max_w = int(cfg.get("system", {}).get("max_frame_width", 1280))

    root = PROJECT_ROOT / "data" / "movement_real"
    items: list[tuple[Path, int]] = []
    for sub, lbl in (("normal", 0), ("abnormal", 1)):
        for p in sorted((root / sub).rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                items.append((p, lbl))

    rows: list[dict[str, Any]] = []
    for idx, (p, lbl) in enumerate(items):
        rec = extract_clip_features(pipeline, p, target_fps=target_fps, max_w=max_w)
        rec["label"] = lbl
        rows.append(rec)
        if (idx + 1) % 30 == 0 or (idx + 1) == len(items):
            print(f"Extracted {idx + 1}/{len(items)} clips ({time.time() - t0:.1f}s elapsed)", flush=True)

    out_path = PROJECT_ROOT / "outputs" / "combined_rich_features.json"
    out_path.write_text(json.dumps({"count": len(rows), "clips": rows}, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rich feature vectors to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

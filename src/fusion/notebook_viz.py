"""Visual inspection and benchmark plotting helpers for Jupyter Notebook walkthroughs."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from sklearn.metrics import roc_curve

from src.core.config import PROJECT_ROOT, load_config
from src.core.video import VideoSource
from src.modules.movement.mcov import compute_weighted_lucas_kanade

from .pipeline import SurveillancePipeline


def _to_h264_mp4(raw_mp4: Path, out_mp4: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg") or str(Path.home() / ".local" / "bin" / "ffmpeg")
    if Path(ffmpeg).exists():
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_mp4),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=False)
        if out_mp4.exists() and out_mp4.stat().st_size > 0:
            return out_mp4
    return raw_mp4


def display_inline_video(video_path: str | Path, width: int = 720) -> None:
    """Embed an MP4 video inline inside Jupyter / VS Code notebooks."""
    p = Path(video_path)
    if not p.exists():
        print(f"Video not found: {p}")
        return
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    html = (
        f'<video width="{width}" controls autoplay muted loop style="border-radius:8px;border:1px solid #334155">'
        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
        "</video>"
    )
    display(HTML(html))


def run_visual_walkthrough(
    video_path: str | Path,
    max_frames: int = 120,
    out_video_path: str | Path = "outputs/notebook_walkthrough.mp4",
    weapon_enabled: bool = True,
    expression_enabled: bool = True,
    movement_enabled: bool = True,
) -> dict[str, Any]:
    """Run SurveillancePipeline visually on a real CCTV clip and plot detections, crops, flow, and timeline."""
    cfg = load_config(overrides={"system": {"save_evidence": False}})
    pipeline = SurveillancePipeline(cfg)
    pipeline.set_module_enabled("weapon", weapon_enabled)
    pipeline.set_module_enabled("expression", expression_enabled)
    pipeline.set_module_enabled("movement", movement_enabled)
    pipeline.reset()

    src_path = Path(video_path)
    out_raw = PROJECT_ROOT / "outputs" / "_nb_raw.mp4"
    out_final = PROJECT_ROOT / out_video_path
    out_final.parent.mkdir(parents=True, exist_ok=True)

    timeline: list[dict[str, Any]] = []
    snapshots: list[tuple[float, str, np.ndarray, dict[str, Any]]] = []
    best_weapon_crop: tuple[np.ndarray, str] | None = None
    best_face_sample: tuple[np.ndarray, dict[str, float], str] | None = None
    best_flow_vis: np.ndarray | None = None
    best_grid: list[list[float]] | None = None

    prev_gray: np.ndarray | None = None
    writer = None
    target_fps = float(cfg.get("system", {}).get("target_fps", 15))
    max_w = int(cfg.get("system", {}).get("max_frame_width", 1280))

    with VideoSource(str(src_path), target_fps=target_fps, max_width=max_w) as vs:
        for fidx, ts, frame in vs.frames():
            if fidx >= max_frames:
                break
            ctx = pipeline.tracker.process_frame(frame, fidx, ts, vs.effective_fps)
            weapons = pipeline.weapon_mod.process(ctx) if pipeline.weapon_mod.enabled else []
            expressions = pipeline.expression_mod.process(ctx) if pipeline.expression_mod.enabled else []
            movement = pipeline.movement_mod.process(ctx) if pipeline.movement_mod.enabled else None

            from src.core.schemas import MovementResult, PipelineResult
            from .visualizer import annotate_frame

            mv = movement or MovementResult()
            level, score, reasons, _ = pipeline.fusion.evaluate(fidx, ts, weapons, expressions, mv)
            res = PipelineResult(
                frame_idx=fidx,
                timestamp_sec=ts,
                threat_level=level,
                threat_score=score,
                persons_count=len(ctx.persons),
                weapons=weapons,
                expressions=expressions,
                movement=mv,
                active_reasons=reasons,
            )
            ann = annotate_frame(ctx, res)
            if writer is None:
                h, w = ann.shape[:2]
                writer = cv2.VideoWriter(str(out_raw), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, vs.effective_fps), (w, h))
            writer.write(ann)

            max_viol = max(mv.person_violence_scores.values(), default=0.0)
            max_agg = max((e.aggression_score for e in expressions if e.quality_ok), default=0.0)
            timeline.append(
                {
                    "frame": fidx,
                    "ts": ts,
                    "threat": score,
                    "mcov": mv.mcov_global_score,
                    "violence": max_viol,
                    "aggression": max_agg,
                    "weapons": len(weapons),
                    "following": len(mv.following_events),
                }
            )
            snapshots.append((score, f"f={fidx} ({ts:.1f}s) | {level.value} {score:.2f}", cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), res.to_dict()))

            # Capture highest-confidence weapon crop
            for wdet in weapons:
                if wdet.bbox is not None and best_weapon_crop is None:
                    h, w = frame.shape[:2]
                    exp = wdet.bbox.expand(0.35, w, h)
                    x1, y1, x2, y2 = exp.as_int_tuple()
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        best_weapon_crop = (cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), f"{wdet.state.value}: {wdet.label} ({wdet.conf:.2f})")

            # Capture clearest face + expression probabilities
            for p in ctx.persons:
                if p.face_quality_ok and p.face_crop is not None:
                    ex = next((e for e in expressions if e.track_id == p.track_id and e.quality_ok and e.scores), None)
                    if ex is not None and best_face_sample is None:
                        best_face_sample = (
                            cv2.cvtColor(p.face_crop, cv2.COLOR_BGR2RGB),
                            ex.scores,
                            f"ID:{p.track_id} {ex.emotion} (agg={ex.aggression_score:.2f})",
                        )

            # Capture optical flow visualization at peak MCOV frame
            gray = cv2.cvtColor(cv2.resize(frame, (240, 180)), cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and (best_flow_vis is None or mv.mcov_global_score >= max(t["mcov"] for t in timeline)):
                u, v = compute_weighted_lucas_kanade(prev_gray, gray)
                mag = np.sqrt(u * u + v * v)
                mag_u8 = np.clip(mag * 45.0, 0, 255).astype(np.uint8)
                flow_rgb = cv2.cvtColor(cv2.applyColorMap(mag_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
                best_flow_vis = flow_rgb
                best_grid = mv.mcov_grid_scores if mv.mcov_grid_scores else None
            prev_gray = gray

    if writer is not None:
        writer.release()

    play_path = _to_h264_mp4(out_raw, out_final)

    # 1. Key frames strip (Start, Mid, Peak Threat)
    if snapshots:
        idxs = sorted({0, len(snapshots) // 2, max(range(len(snapshots)), key=lambda i: snapshots[i][0])})
        fig, axes = plt.subplots(1, len(idxs), figsize=(6 * len(idxs), 4.2))
        if len(idxs) == 1:
            axes = [axes]
        for ax, i in zip(axes, idxs):
            _, title, rgb, _ = snapshots[i]
            ax.imshow(rgb)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"Visual Detection Frames — {src_path.name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.show()

    # 2. Module Inspection Row (Weapon ROI | Face + Emotion Bars | Optical Flow & MCOV Grid)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    if best_weapon_crop is not None:
        axes[0].imshow(best_weapon_crop[0])
        axes[0].set_title(best_weapon_crop[1], fontsize=10)
    else:
        axes[0].text(0.5, 0.5, "No Weapon Detected in Clip", ha="center", va="center")
        axes[0].set_title("Module 1: Weapon ROI", fontsize=10)
    axes[0].axis("off")

    if best_face_sample is not None:
        _, scores, ftitle = best_face_sample
        emos = list(scores.keys())
        vals = [scores[k] for k in emos]
        axes[1].barh(emos, vals, color=["#ef4444" if e in ("anger", "disgust", "fear") else "#3b82f6" for e in emos])
        axes[1].set_xlim(0, 1.0)
        axes[1].set_title(f"Module 2: {ftitle}", fontsize=10)
    else:
        axes[1].text(0.5, 0.5, "No Clear Frontal Face\n(Quality Gate Active)", ha="center", va="center")
        axes[1].set_title("Module 2: Facial Expression", fontsize=10)

    if best_flow_vis is not None:
        axes[2].imshow(best_flow_vis)
        axes[2].set_title("Module 3: Weighted LK Optical Flow Magnitude", fontsize=10)
    else:
        axes[2].text(0.5, 0.5, "Insufficient frames", ha="center", va="center")
    axes[2].axis("off")
    plt.tight_layout()
    plt.show()

    # 3. Timeline Plot
    if timeline:
        ts_arr = [t["ts"] for t in timeline]
        plt.figure(figsize=(14, 3.6))
        plt.plot(ts_arr, [t["threat"] for t in timeline], label="Fused Threat Score", linewidth=2.2, color="#ef4444")
        plt.plot(ts_arr, [t["mcov"] for t in timeline], label="MCOV Motion Anomaly (Paper 2)", linestyle="--", color="#f59e0b")
        plt.plot(ts_arr, [t["violence"] for t in timeline], label="Pose Violence Kinematics", linestyle=":", color="#8b5cf6")
        plt.plot(ts_arr, [t["aggression"] for t in timeline], label="Facial/Context Aggression (HSEmotion+EMOTIC)", linestyle="-.", color="#10b981")
        f_th = cfg.get("fusion", {}).get("thresholds", {})
        t_med = float(f_th.get("medium", 0.32))
        t_high = float(f_th.get("high", 0.58))
        t_crit = float(f_th.get("critical", 0.78))
        plt.axhline(t_med, color="#f59e0b", alpha=0.45, linestyle="--", label=f"MEDIUM ({t_med:.2f})")
        plt.axhline(t_high, color="#fb7185", alpha=0.45, linestyle="--", label=f"HIGH ({t_high:.2f})")
        plt.axhline(t_crit, color="#dc2626", alpha=0.45, linestyle="--", label=f"CRITICAL ({t_crit:.2f})")
        plt.ylim(-0.02, 1.05)
        plt.xlabel("Timestamp (s)")
        plt.ylabel("Risk Score")
        plt.title("Per-Frame Multi-Module Risk & Fusion Timeline")
        plt.legend(loc="upper right", ncol=3, fontsize=8)
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()

    print(f"Annotated video saved to: {play_path}")
    display_inline_video(play_path)
    return {"frames": len(timeline), "annotated_video": str(play_path), "peak_threat": max((t["threat"] for t in timeline), default=0.0)}


def plot_combined_benchmark(benchmark_json: str | Path = "outputs/combined_benchmark.json") -> dict[str, Any]:
    """Load combined benchmark JSON and plot Confusion Matrix, ROC Curve, and Module Trigger Breakdown."""
    path = PROJECT_ROOT / benchmark_json
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data["summary"]
    clips = data["clips"]

    y_true = np.array([c["label"] for c in clips], dtype=np.int64)
    y_score = np.array([c["peak_score"] for c in clips], dtype=np.float64)
    cm = np.array(summary["confusion_matrix"])

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    # 1) Confusion Matrix
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1], labels=["Pred Normal", "Pred Threat"])
    axes[0].set_yticks([0, 1], labels=["True Normal", "True Threat"])
    for r in range(2):
        for c_idx in range(2):
            axes[0].text(c_idx, r, str(cm[r, c_idx]), ha="center", va="center", fontsize=14, fontweight="bold", color="white" if cm[r, c_idx] > cm.max() * 0.5 else "black")
    axes[0].set_title(f"Combined Confusion Matrix\nAcc={summary['accuracy']*100:.2f}% | F1={summary['f1_threat']*100:.2f}%")

    # 2) ROC Curve (Peak Frame vs Top-5 Persistent Frames)
    y_top5 = np.array([c.get("top5_mean_score", c["peak_score"]) for c in clips], dtype=np.float64)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fpr5, tpr5, _ = roc_curve(y_true, y_top5)
    from sklearn.metrics import roc_auc_score
    auc5 = roc_auc_score(y_true, y_top5)
    axes[1].plot(fpr, tpr, linewidth=1.8, alpha=0.75, label=f"Peak Frame AUC = {summary['roc_auc']:.4f}")
    axes[1].plot(fpr5, tpr5, linewidth=2.4, label=f"Top-5 Persistent AUC = {auc5:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].scatter([summary["eer"]], [summary["rd_at_eer"]], color="red", zorder=5, label=f"Peak EER = {summary['eer']*100:.2f}%")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("Combined End-to-End ROC Curve")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.25)

    # 3) Module Trigger Rates
    tn = summary["trigger_rates_normal"]
    tt = summary["trigger_rates_threat"]
    keys = list(tn.keys())
    short_labels = ["Weapon", "MCOV", "Pose Viol.", "Following", "Expr Agg.", "Expr Dist."]
    x = np.arange(len(keys))
    w = 0.35
    axes[2].bar(x - w / 2, [tn[k] * 100 for k in keys], width=w, label="Normal Clips", color="#60a5fa")
    axes[2].bar(x + w / 2, [tt[k] * 100 for k in keys], width=w, label="Threat Clips", color="#f87171")
    axes[2].set_xticks(x, labels=short_labels, rotation=22, ha="right")
    axes[2].set_ylabel("Clips Triggered (%)")
    axes[2].set_title("Per-Module Trigger Rates (Normal vs Threat)")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.show()
    return summary

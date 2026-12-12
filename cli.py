"""CLI runner for standalone modules or integrated CCTV surveillance pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.core.config import load_config
from src.core.video import VideoSource
from src.fusion import SurveillancePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="An Intelligent Threat Detection Framework for Smart Surveillance CLI")
    parser.add_argument("--source", required=True, help="Video file path, webcam index (e.g. 0), or RTSP URL")
    parser.add_argument("--mode", choices=["full", "weapon", "expression", "movement"], default="full")
    parser.add_argument("--config", default=None, help="Path to custom YAML config")
    parser.add_argument("--out-video", default=None, help="Optional path to save annotated MP4")
    parser.add_argument("--out-json", default=None, help="Optional path to save JSON summary")
    parser.add_argument("--show", action="store_true", help="Display annotated live window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    pipeline = SurveillancePipeline(cfg)

    if args.mode != "full":
        pipeline.set_module_enabled("weapon", args.mode == "weapon")
        pipeline.set_module_enabled("expression", args.mode == "expression")
        pipeline.set_module_enabled("movement", args.mode == "movement")

    target_fps = float(cfg.get("system", {}).get("target_fps", 15))
    max_w = int(cfg.get("system", {}).get("max_frame_width", 1280))

    writer = None
    records = []
    with VideoSource(args.source, target_fps=target_fps, max_width=max_w) as vs:
        for fidx, ts, frame in vs.frames():
            res, ann = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)
            if args.out_video:
                if writer is None:
                    Path(args.out_video).parent.mkdir(parents=True, exist_ok=True)
                    h, w = ann.shape[:2]
                    writer = cv2.VideoWriter(args.out_video, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, vs.effective_fps), (w, h))
                writer.write(ann)
            if res.active_reasons or res.incident is not None:
                records.append(res.to_dict())
            if args.show:
                cv2.imshow("Smart Surveillance Threat Detection", ann)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(records, indent=2), encoding="utf-8")

    print(f"Processed source={args.source} mode={args.mode}. Flagged frames={len(records)}.")


if __name__ == "__main__":
    main()

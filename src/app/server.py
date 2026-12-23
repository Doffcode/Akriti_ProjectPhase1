"""FastAPI REST + WebSocket server for video upload analysis, live streams, module toggles, and incident logs."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.core.config import PROJECT_ROOT, load_config, resolve_device
from src.core.video import VideoSource
from src.fusion import SurveillancePipeline


class ModuleToggleRequest(BaseModel):
    module: str
    enabled: bool


def create_app(config_path: str | Path | None = None) -> FastAPI:
    cfg = load_config(config_path)
    pipeline = SurveillancePipeline(cfg)

    app = FastAPI(title="An Intelligent Threat Detection Framework for Smart Surveillance", version="1.0.0")
    web_dir = PROJECT_ROOT / "web"
    outputs_dir = PROJECT_ROOT / "outputs"
    uploads_dir = outputs_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)

    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")
    app.mount("/outputs", StaticFiles(directory=str(outputs_dir)), name="outputs")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(web_dir / "index.html"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "device": resolve_device(cfg.get("system", {}).get("device", "auto")),
            "modules": {
                "weapon": {
                    "enabled": pipeline.weapon_mod.enabled,
                    "custom_weights": pipeline.weapon_mod._using_custom_weights,
                },
                "expression": {
                    "enabled": pipeline.expression_mod.enabled,
                    "trained": pipeline.expression_mod.is_ready,
                    "backend": pipeline.expression_mod.backend,
                    "emotic_fallback": pipeline.expression_mod.has_emotic_fallback,
                },
                "movement": {
                    "enabled": pipeline.movement_mod.enabled,
                    "mcov_trained": pipeline.movement_mod.mcov.is_fitted,
                },
            },
        }

    @app.post("/api/modules/toggle")
    def toggle_module(req: ModuleToggleRequest) -> dict[str, Any]:
        try:
            pipeline.set_module_enabled(req.module, req.enabled)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"module": req.module, "enabled": req.enabled}

    @app.get("/api/incidents")
    def list_incidents(limit: int = 50) -> dict[str, Any]:
        return {"incidents": pipeline.evidence.list_recent(limit=limit)}

    def _transcode_h264(src_mp4: Path, dst_mp4: Path) -> Path:
        ffmpeg = shutil.which("ffmpeg") or str(Path.home() / ".local" / "bin" / "ffmpeg")
        if Path(ffmpeg).exists():
            res = subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(src_mp4), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst_mp4)],
                check=False,
            )
            if res.returncode == 0 and dst_mp4.exists() and dst_mp4.stat().st_size > 0:
                return dst_mp4
        return src_mp4

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    @app.post("/api/analyze/upload")
    async def analyze_upload(
        file: UploadFile = File(...),
        weapon_enabled: bool = Form(True),
        expression_enabled: bool = Form(True),
        movement_enabled: bool = Form(True),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
        job_id = uuid.uuid4().hex[:10]
        in_path = uploads_dir / f"{job_id}_in{suffix}"

        data = await file.read()
        in_path.write_bytes(data)

        pipeline.set_module_enabled("weapon", weapon_enabled)
        pipeline.set_module_enabled("expression", expression_enabled)
        pipeline.set_module_enabled("movement", movement_enabled)
        pipeline.reset()

        # --- Image Upload Path ---
        if suffix in IMAGE_EXTS:
            img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
            res, ann = pipeline.process_frame(img, frame_idx=0, timestamp_sec=0.0, fps=15.0)
            # If only expression mode is active and the image is a face crop (<=224px) or no full-person box was found, score directly via HSEmotion
            if expression_enabled and not weapon_enabled and not movement_enabled and (max(img.shape[:2]) <= 224 or not res.expressions) and pipeline.expression_mod._hsemotion is not None:
                scores = pipeline.expression_mod._hsemotion.predict_proba(img)
                agg, dist = pipeline.expression_mod._hsemotion.compute_risk_scores(scores)
                top, top_p = max(scores.items(), key=lambda kv: kv[1]) if scores else ("unknown", 0.0)
                peak_sc = round(max(agg, dist), 3)
                peak_lvl = "HIGH" if peak_sc >= 0.58 else ("MEDIUM" if peak_sc >= 0.42 else "LOW" if peak_sc >= 0.18 else "NONE")
                # Render onto a crisp upscaled canvas with a dedicated top header bar so the face is unobstructed
                disp = cv2.resize(img, (480, max(240, int(480 * img.shape[0] / max(1, img.shape[1])))), interpolation=cv2.INTER_CUBIC) if max(img.shape[:2]) < 480 else img.copy()
                header_h = 54
                ann = np.full((disp.shape[0] + header_h, disp.shape[1], 3), (18, 24, 34), dtype=np.uint8)
                ann[header_h:, :] = disp
                cv2.rectangle(ann, (0, header_h), (ann.shape[1] - 1, ann.shape[0] - 1), (56, 189, 248) if peak_lvl != "HIGH" else (0, 100, 255), 3)
                cv2.putText(ann, f"HSEmotion: {top} ({top_p:.2f}) | {peak_lvl} ({peak_sc:.2f})", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 246, 255), 2, cv2.LINE_AA)
                cv2.putText(ann, f"Aggression={agg:.2f} | Distress={dist:.2f}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1, cv2.LINE_AA)
                res_dict = res.to_dict()
                res_dict["expressions"] = [{"track_id": 0, "emotion": top, "scores": {k: round(v, 3) for k, v in scores.items()}, "aggression_score": round(agg, 3), "distress_score": round(dist, 3), "quality_ok": True, "backend_used": "hsemotion"}]
                res_dict["threat_score"] = peak_sc
                res_dict["threat_level"] = peak_lvl
                res_dict["active_reasons"] = [f"Direct face HSEmotion: {top} ({top_p:.2f}) — agg={agg:.2f}, dist={dist:.2f}"]
            else:
                res_dict = res.to_dict()
                peak_sc = round(res.threat_score, 3)
                peak_lvl = res.threat_level.value

            out_img = uploads_dir / f"{job_id}_annotated.jpg"
            cv2.imwrite(str(out_img), ann)
            return {
                "job_id": job_id,
                "media_type": "image",
                "annotated_image_url": f"/outputs/uploads/{out_img.name}",
                "annotated_video_url": None,
                "peak_threat_level": peak_lvl,
                "peak_threat_score": peak_sc,
                "incidents": [res.incident.to_dict()] if res.incident else [],
                "timeline": [res_dict],
            }

        # --- Video Upload Path ---
        raw_out = uploads_dir / f"{job_id}_raw.mp4"
        out_path = uploads_dir / f"{job_id}_annotated.mp4"

        target_fps = float(cfg.get("system", {}).get("target_fps", 15))
        max_w = int(cfg.get("system", {}).get("max_frame_width", 1280))

        writer = None
        timeline: list[dict[str, Any]] = []
        incidents: list[dict[str, Any]] = []
        peak_score = 0.0
        peak_level = "NONE"

        with VideoSource(str(in_path), target_fps=target_fps, max_width=max_w) as vs:
            for fidx, ts, frame in vs.frames():
                res, ann = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)
                if writer is None:
                    h, w = ann.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(raw_out), fourcc, max(1.0, vs.effective_fps), (w, h))
                writer.write(ann)
                if res.threat_score > peak_score:
                    peak_score = res.threat_score
                    peak_level = res.threat_level.value
                if res.incident is not None:
                    incidents.append(res.incident.to_dict())
                if res.active_reasons or fidx % 10 == 0:
                    timeline.append(res.to_dict())

        if writer is not None:
            writer.release()

        final_mp4 = _transcode_h264(raw_out, out_path)
        if final_mp4 == out_path and raw_out.exists():
            raw_out.unlink(missing_ok=True)
        return {
            "job_id": job_id,
            "media_type": "video",
            "annotated_image_url": None,
            "annotated_video_url": f"/outputs/uploads/{final_mp4.name}",
            "peak_threat_level": peak_level,
            "peak_threat_score": round(peak_score, 3),
            "incidents": incidents,
            "timeline": timeline[-100:],
        }

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            init_msg = await websocket.receive_text()
            params = json.loads(init_msg)
            source = params.get("source", "0")
            pipeline.set_module_enabled("weapon", bool(params.get("weapon", True)))
            pipeline.set_module_enabled("expression", bool(params.get("expression", True)))
            pipeline.set_module_enabled("movement", bool(params.get("movement", True)))
            pipeline.reset()

            target_fps = float(cfg.get("system", {}).get("target_fps", 15))
            max_w = int(cfg.get("system", {}).get("max_frame_width", 1280))

            with VideoSource(source, target_fps=target_fps, max_width=max_w) as vs:
                for fidx, ts, frame in vs.frames():
                    res, ann = pipeline.process_frame(frame, fidx, ts, fps=vs.effective_fps)
                    ok, jpg = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    payload = {
                        "result": res.to_dict(),
                        "image_b64": base64.b64encode(jpg.tobytes()).decode("ascii") if ok else None,
                    }
                    await websocket.send_text(json.dumps(payload))
                    await asyncio.sleep(0.005)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            await websocket.send_text(json.dumps({"error": str(exc)}))

    return app


app = create_app()

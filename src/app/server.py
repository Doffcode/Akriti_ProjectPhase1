"""FastAPI REST + WebSocket server for video upload analysis, live streams, module toggles, and incident logs."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from pathlib import Path
from typing import Any

import cv2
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

    @app.post("/api/analyze/upload")
    async def analyze_upload(
        file: UploadFile = File(...),
        weapon_enabled: bool = Form(True),
        expression_enabled: bool = Form(True),
        movement_enabled: bool = Form(True),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
        job_id = uuid.uuid4().hex[:10]
        in_path = uploads_dir / f"{job_id}_in{suffix}"
        out_path = uploads_dir / f"{job_id}_annotated.mp4"

        data = await file.read()
        in_path.write_bytes(data)

        pipeline.set_module_enabled("weapon", weapon_enabled)
        pipeline.set_module_enabled("expression", expression_enabled)
        pipeline.set_module_enabled("movement", movement_enabled)
        pipeline.reset()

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
                    writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, vs.effective_fps), (w, h))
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

        return {
            "job_id": job_id,
            "annotated_video_url": f"/outputs/uploads/{out_path.name}",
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

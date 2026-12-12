"""SQLite + JSONL incident logging and JPEG/MP4 evidence persistence."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.config import PROJECT_ROOT
from src.core.schemas import IncidentEvent
from src.core.video import RollingFrameBuffer


class EvidenceStore:
    """Persists snapshots, evidence clips, and queryable incident records."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        scfg = cfg.get("system", {})
        self.enabled = bool(scfg.get("save_evidence", True))
        self.evidence_dir = PROJECT_ROOT / scfg.get("evidence_dir", "outputs/evidence")
        self.db_path = PROJECT_ROOT / scfg.get("db_path", "outputs/incidents.db")
        self.jsonl_path = self.evidence_dir / "incidents.jsonl"

        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    event_id TEXT PRIMARY KEY,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    timestamp_sec REAL,
                    frame_idx INTEGER,
                    threat_level TEXT,
                    score REAL,
                    track_ids TEXT,
                    categories TEXT,
                    reasons TEXT,
                    snapshot_path TEXT,
                    clip_path TEXT
                )
                """
            )
            conn.commit()

    def record(
        self,
        incident: IncidentEvent,
        annotated_frame: np.ndarray,
        frame_buffer: RollingFrameBuffer | None = None,
        fps: float = 15.0,
    ) -> IncidentEvent:
        if self.enabled:
            snap_file = self.evidence_dir / f"{incident.event_id}_f{incident.frame_idx}.jpg"
            cv2.imwrite(str(snap_file), annotated_frame)
            incident.snapshot_path = str(snap_file)

            if frame_buffer is not None:
                clip_file = self.evidence_dir / f"{incident.event_id}_f{incident.frame_idx}.mp4"
                saved_clip = frame_buffer.dump_mp4(clip_file, fps=fps)
                incident.clip_path = saved_clip

            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(incident.to_dict()) + "\n")

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO incidents
                (event_id, timestamp_sec, frame_idx, threat_level, score, track_ids, categories, reasons, snapshot_path, clip_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    incident.event_id,
                    incident.timestamp_sec,
                    incident.frame_idx,
                    incident.threat_level.value,
                    incident.score,
                    json.dumps(incident.track_ids),
                    json.dumps(incident.categories),
                    json.dumps(incident.reasons),
                    incident.snapshot_path,
                    incident.clip_path,
                ),
            )
            conn.commit()
        return incident

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM incidents ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for col in ("track_ids", "categories", "reasons"):
                d[col] = json.loads(d[col]) if d[col] else []
            out.append(d)
        return out

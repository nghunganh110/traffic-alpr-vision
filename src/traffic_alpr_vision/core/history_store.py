"""SQLite persistence layer for ALPR vehicle and license plate detection history."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PlateHistoryStore:
    """Thread-safe SQLite store for vehicle/plate recognition events across cameras."""

    def __init__(self, db_path: str | Path = "data/alpr_history.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS plate_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    vehicle_type TEXT,
                    license_plate TEXT,
                    confidence REAL,
                    bbox_json TEXT,
                    plate_bbox_json TEXT,
                    source TEXT NOT NULL DEFAULT 'alpr'
                );
                CREATE INDEX IF NOT EXISTS idx_plate_events_camera_ts
                    ON plate_events (camera_id, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_plate_events_plate
                    ON plate_events (license_plate);
                """
            )
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(plate_events)")}
                if "track_state" not in columns:
                    self._conn.execute("ALTER TABLE plate_events ADD COLUMN track_state INTEGER NOT NULL DEFAULT 0")
                    self._conn.execute("ALTER TABLE plate_events ADD COLUMN vote_count INTEGER NOT NULL DEFAULT 0")
                    self._conn.execute("ALTER TABLE plate_events ADD COLUMN stability_score REAL NOT NULL DEFAULT 0")
                    self._conn.execute("ALTER TABLE plate_events ADD COLUMN confirmed_plate TEXT")
                    # Preserve original rows for audit. Only the strongest legacy read is visible.
                    self._conn.execute("""
                        WITH ranked AS (
                            SELECT id, ROW_NUMBER() OVER (
                                PARTITION BY camera_id, track_id
                                ORDER BY CASE WHEN license_plate IS NULL OR
                                    lower(license_plate) IN ('', 'nan', 'unknown') THEN 1 ELSE 0 END,
                                    confidence DESC, id ASC
                            ) AS rank
                            FROM plate_events WHERE source IN ('alpr', 'stream')
                        )
                        UPDATE plate_events SET track_state =
                            CASE WHEN id IN (SELECT id FROM ranked WHERE rank = 1) THEN 1 ELSE -1 END
                        WHERE source IN ('alpr', 'stream')
                    """)
                if "global_id" not in columns:
                    self._conn.execute("ALTER TABLE plate_events ADD COLUMN global_id TEXT")
                self._conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_plate_events_global_id
                    ON plate_events(global_id)
                """)
                self._conn.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_plate_track
                    ON plate_events(camera_id, track_id) WHERE track_state = 1
                """)
                self._conn.execute("""
                    CREATE TABLE IF NOT EXISTS track_sequences (
                        camera_id TEXT PRIMARY KEY, last_id INTEGER NOT NULL
                    )
                """)
                self._conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_plate_camera_track
                    ON plate_events(camera_id, track_id)
                """)

    def allocate_track_id(self, camera_id: str) -> int:
        """Reserve IDs before assignment so resets and worker restarts cannot reuse them."""
        with self._lock, self._conn:
            row = self._conn.execute("""
                INSERT INTO track_sequences(camera_id, last_id)
                SELECT ?, COALESCE(MAX(track_id), 0) + 1 FROM plate_events WHERE camera_id = ?
                ON CONFLICT(camera_id) DO UPDATE SET last_id = MAX(last_id + 1, excluded.last_id)
                RETURNING last_id
            """, (camera_id, camera_id)).fetchone()
            return int(row[0])

    def record(self, **fields: Any) -> int:
        return self.record_event(**fields)[0]

    def record_event(
        self,
        *,
        camera_id: str,
        track_id: int,
        vehicle_type: str | None = None,
        license_plate: str | None = None,
        confidence: float | None = None,
        bbox: list[float] | dict[str, float] | None = None,
        plate_bbox: list[float] | dict[str, float] | None = None,
        source: str = "alpr",
        timestamp: str | None = None,
        vote_count: int = 0,
        stability_score: float = 0.0,
        confirmed_plate: str | None = None,
        global_id: str | None = None,
        tracked: bool = True,
        min_vlm_override_confidence: float = 0.75,
    ) -> tuple[int, bool]:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        params = (
            ts, camera_id, int(track_id), vehicle_type, license_plate, confidence,
            json.dumps(bbox) if bbox is not None else None,
            json.dumps(plate_bbox) if plate_bbox is not None else None,
            source, int(tracked), vote_count, stability_score, confirmed_plate, global_id,
        )
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute("""
                SELECT id, source, license_plate, confidence, confirmed_plate, stability_score, vote_count, global_id
                FROM plate_events WHERE camera_id = ? AND track_id = ? AND track_state = 1
                """, (camera_id, track_id)).fetchone() if tracked else None
            if row is None:
                cur = self._conn.execute("""
                    INSERT INTO plate_events (
                        timestamp, camera_id, track_id, vehicle_type, license_plate,
                        confidence, bbox_json, plate_bbox_json, source, track_state,
                        vote_count, stability_score, confirmed_plate, global_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, params)
                return int(cur.lastrowid), True
            previous_rank = (bool(row["confirmed_plate"]), row["stability_score"] if row["confirmed_plate"] else 0,
                             row["confidence"] or 0, row["vote_count"])
            new_rank = (bool(confirmed_plate), stability_score if confirmed_plate else 0,
                        confidence or 0, vote_count)
            if row["source"] == "vlm_auto" and (
                not confirmed_plate or (confidence or 0) < min_vlm_override_confidence
            ):
                if global_id and global_id != row["global_id"]:
                    self._conn.execute(
                        "UPDATE plate_events SET global_id = ? WHERE id = ?",
                        (global_id, row["id"]),
                    )
                return int(row["id"]), False
            if license_plate and license_plate.lower() not in {"nan", "unknown"} and (
                not row["license_plate"] or row["license_plate"].lower() in {"nan", "unknown"} or
                new_rank > previous_rank
            ):
                self._conn.execute("""
                    UPDATE plate_events SET vehicle_type = COALESCE(?, vehicle_type),
                        license_plate = ?, confidence = ?, bbox_json = COALESCE(?, bbox_json),
                        plate_bbox_json = COALESCE(?, plate_bbox_json), source = ?, vote_count = ?,
                        stability_score = ?, confirmed_plate = ?, global_id = COALESCE(?, global_id) WHERE id = ?
                    """, (*params[3:9], vote_count, stability_score, confirmed_plate, global_id, row["id"]))
            elif global_id and global_id != row["global_id"]:
                self._conn.execute(
                    "UPDATE plate_events SET global_id = ? WHERE id = ?",
                    (global_id, row["id"]),
                )
            return int(row["id"]), False

    def verify_with_vlm(self, event_id: int, plate: str, confidence_threshold: float) -> bool:
        """Apply a delayed verification only while stronger OCR evidence is absent."""
        with self._lock, self._conn:
            cur = self._conn.execute("""
                UPDATE plate_events
                SET license_plate = ?, source = 'vlm_auto', confidence = NULL,
                    confirmed_plate = NULL, vote_count = 0, stability_score = 0
                WHERE id = ? AND track_state = 1 AND source != 'vlm_auto'
                    AND COALESCE(confidence, 0) < ?
            """, (plate, event_id, confidence_threshold))
            return bool(cur.rowcount)

    def query(
        self,
        *,
        camera_id: str | None = None,
        plate: str | None = None,
        global_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = ["track_state >= 0"]
        params: list[Any] = []
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if global_id:
            clauses.append("global_id = ?")
            params.append(global_id)
        if plate:
            clauses.append(
                "(UPPER(license_plate) LIKE ? OR "
                "REPLACE(REPLACE(REPLACE(UPPER(license_plate), '-', ''), '.', ''), ' ', '') LIKE ?)"
            )
            normalized = plate.upper().replace("-", "").replace(".", "").replace(" ", "")
            params.extend((f"%{plate.upper()}%", f"%{normalized}%"))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, timestamp, camera_id, track_id, global_id, vehicle_type,
                   license_plate, confidence, bbox_json, plate_bbox_json, source,
                   confirmed_plate, vote_count, stability_score
            FROM plate_events
            {where}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(max(1, min(int(limit), 500)))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "camera_id": row["camera_id"],
                    "track_id": row["track_id"],
                    "global_id": row["global_id"],
                    "vehicle_type": row["vehicle_type"],
                    "license_plate": row["license_plate"],
                    "confidence": row["confidence"],
                    "bbox": json.loads(row["bbox_json"]) if row["bbox_json"] else None,
                    "plate_bbox": json.loads(row["plate_bbox_json"]) if row["plate_bbox_json"] else None,
                    "source": row["source"],
                    "confirmed_plate": row["confirmed_plate"],
                    "vote_count": row["vote_count"],
                    "stability_score": row["stability_score"],
                }
            )
        return results

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM plate_events WHERE track_state >= 0").fetchone()[0]
            plates = self._conn.execute(
                "SELECT COUNT(DISTINCT license_plate) FROM plate_events WHERE track_state >= 0 AND license_plate IS NOT NULL AND license_plate != ''"
            ).fetchone()[0]
            cameras = self._conn.execute(
                "SELECT COUNT(DISTINCT camera_id) FROM plate_events WHERE track_state >= 0"
            ).fetchone()[0]
            global_ids = self._conn.execute(
                "SELECT COUNT(DISTINCT global_id) FROM plate_events WHERE track_state >= 0 AND global_id IS NOT NULL AND global_id != ''"
            ).fetchone()[0]
        return {
            "total_events": int(total),
            "unique_plates": int(plates),
            "cameras_seen": int(cameras),
            "unique_global_ids": int(global_ids),
        }

    def max_global_id_counter(self, prefix: str = "G-") -> int:
        """Return the highest numeric suffix among persisted global_ids so restarts avoid reuse."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT global_id FROM plate_events WHERE global_id LIKE ?",
                (f"{prefix}%",),
            ).fetchall()
        highest = 0
        for row in rows:
            raw = str(row[0] or "")
            if raw.startswith(prefix):
                tail = raw[len(prefix) :]
                if tail.isdigit():
                    highest = max(highest, int(tail))
        return highest

    def close(self) -> None:
        with self._lock:
            self._conn.close()

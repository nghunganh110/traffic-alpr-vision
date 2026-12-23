"""Thread-safe multi-camera session manager and ONNX-first ALPR pipeline."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from traffic_alpr_vision.core.plate_consensus import PlateConsensus, normalize_plate
from traffic_alpr_vision.core.preprocessing import enhance_frame_adaptive
from traffic_alpr_vision.core.utils import Vehicle, check_image_size, crop_expanded_plate
from traffic_alpr_vision.tracking.bytetrack_lite import ByteTrackLite
from traffic_alpr_vision.tracking.reid import CrossCameraReIDManager

logger = logging.getLogger(__name__)

VEHICLE_CLASSES_EN = [
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle",
    "van",
]


@dataclass
class CameraSession:
    """Isolated per-camera tracking state and lock."""

    camera_id: str
    tracker: ByteTrackLite = field(default_factory=ByteTrackLite)
    vehicles: dict[int, Vehicle] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    consensus: dict[int, PlateConsensus] = field(default_factory=dict)
    low_reads: dict[int, int] = field(default_factory=dict)
    pending_vlm: dict[int, np.ndarray] = field(default_factory=dict)
    submitted_vlm: set[int] = field(default_factory=set)
    published_tracks: set[int] = field(default_factory=set)
    vote_window: int = 7
    frame_count: int = 0
    active_tracks: int = 0
    last_seen: float = field(default_factory=time.monotonic)

    def reset(self) -> None:
        with self.lock:
            self.tracker.reset()
            self.vehicles.clear()
            self.consensus.clear()
            self.low_reads.clear()
            self.pending_vlm.clear()
            self.submitted_vlm.clear()
            self.published_tracks.clear()
            self.frame_count = 0
            self.active_tracks = 0
            self.last_seen = time.monotonic()


class CameraSessionManager:
    """Manages isolated per-camera tracker sessions with TTL eviction.

    Solves the single-global-tracker race condition when multiple cameras or
    clients post frames concurrently to `/predict/frame`.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        max_sessions: int = 64,
        tracker_factory: Callable[[], ByteTrackLite] | None = None,
        track_id_factory: Callable[[str], int] | None = None,
        vote_window: int = 7,
    ) -> None:
        if max_sessions < 1 or vote_window < 1 or ttl_seconds <= 0:
            raise ValueError("Camera session limits must be positive")
        self.vote_window = vote_window
        self.track_id_factory = track_id_factory
        self.ttl_seconds = float(ttl_seconds)
        self.max_sessions = int(max_sessions)
        self._tracker_factory = tracker_factory or ByteTrackLite
        self._sessions: dict[str, CameraSession] = {}
        self._registry_lock = threading.Lock()

    def get_or_create(self, camera_id: str) -> CameraSession:
        cam = (camera_id or "default").strip() or "default"
        now = time.monotonic()
        with self._registry_lock:
            self._evict_expired_locked(now)
            session = self._sessions.get(cam)
            if session is None:
                if len(self._sessions) >= self.max_sessions:
                    oldest_key = min(self._sessions, key=lambda k: self._sessions[k].last_seen)
                    del self._sessions[oldest_key]
                tracker = self._tracker_factory()
                if self.track_id_factory is not None:
                    tracker.track_id_factory = lambda: self.track_id_factory(cam)
                session = CameraSession(
                    camera_id=cam,
                    tracker=tracker,
                    vote_window=self.vote_window,
                    last_seen=now,
                )
                self._sessions[cam] = session
            else:
                session.last_seen = now
            return session

    def reset(self, camera_id: str | None = None) -> list[str]:
        with self._registry_lock:
            if camera_id is None:
                cleared = list(self._sessions.keys())
                for sess in self._sessions.values():
                    sess.reset()
                return cleared
            sess = self._sessions.get(camera_id)
            if sess is not None:
                sess.reset()
                return [camera_id]
            return []

    def list_sessions(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._registry_lock:
            self._evict_expired_locked(now)
            return [
                {
                    "camera_id": s.camera_id,
                    "frame_count": s.frame_count,
                    "active_tracks": s.active_tracks,
                    "idle_seconds": round(max(0.0, now - s.last_seen), 2),
                }
                for s in self._sessions.values()
            ]

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            cid
            for cid, sess in self._sessions.items()
            if (now - sess.last_seen) > self.ttl_seconds
        ]
        for cid in expired:
            del self._sessions[cid]


class OnnxEdgeALPRPipeline:
    """Stateless ONNX-first detector pair that pairs with per-camera ByteTrack sessions.

    Runs vehicle & plate detection directly on ONNX Runtime (CUDA or CPU) with zero
    dependency on Ultralytics or PaddleOCR, while supporting an optional OCR hook.
    """

    def __init__(
        self,
        vehicle_onnx_path: str,
        plate_onnx_path: str,
        *,
        vehicle_conf: float = 0.45,
        plate_conf: float = 0.25,
        providers: list[str] | None = None,
        ocr_reader: Callable[[np.ndarray], tuple[str, float]] | None = None,
        adaptive_preprocess: bool = True,
        fallback_threshold: float | None = None,
        reid_manager: CrossCameraReIDManager | None = None,
    ) -> None:
        from traffic_alpr_vision.detectors.yolo.YOLOv8 import YOLOv8

        self.vehicle_detector = YOLOv8(vehicle_onnx_path, conf_thres=vehicle_conf, providers=providers)
        self.plate_detector = YOLOv8(plate_onnx_path, conf_thres=plate_conf, providers=providers)
        self.ocr_reader = ocr_reader
        self.fallback_threshold = fallback_threshold
        self.adaptive_preprocess = adaptive_preprocess
        self.reid_manager = reid_manager
        self._infer_lock = threading.Lock()

    def process_session_frame(
        self,
        session: CameraSession,
        frame: np.ndarray,
    ) -> dict[int, Vehicle]:
        infer_frame = enhance_frame_adaptive(frame)[0] if self.adaptive_preprocess else frame
        with self._infer_lock:
            v_boxes, v_scores, v_cls = self.vehicle_detector(infer_frame)

        dets = (
            np.column_stack([np.asarray(v_boxes, dtype=np.float32), np.asarray(v_scores, dtype=np.float32)])
            if len(v_boxes) > 0
            else np.empty((0, 5), dtype=np.float32)
        )

        with session.lock:
            session.frame_count += 1
            session.last_seen = time.monotonic()
            tracked = session.tracker.update(dets)

            active_vehicles: dict[int, Vehicle] = {}
            h, w = frame.shape[:2]
            for row in tracked:
                x1, y1, x2, y2, tid_f = row
                tid = int(tid_f)
                vehicle = session.vehicles.get(tid) or Vehicle(track_id=tid)
                vehicle.bbox_xyxy = np.array([x1, y1, x2, y2], dtype=np.float32)

                # Assign vehicle class from closest raw detection
                if len(v_boxes) > 0:
                    centers_v = np.column_stack(
                        [(np.asarray(v_boxes)[:, 0] + np.asarray(v_boxes)[:, 2]) / 2.0,
                         (np.asarray(v_boxes)[:, 1] + np.asarray(v_boxes)[:, 3]) / 2.0]
                    )
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    nearest = int(np.argmin(np.sum((centers_v - np.array([cx, cy])) ** 2, axis=1)))
                    cls_idx = int(v_cls[nearest])
                    vehicle.vehicle_type = (
                        VEHICLE_CLASSES_EN[cls_idx]
                        if 0 <= cls_idx < len(VEHICLE_CLASSES_EN)
                        else f"class_{cls_idx}"
                    )

                # Detect license plate within vehicle crop
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                crop = frame[iy1:iy2, ix1:ix2]
                if crop.size > 0:
                    vehicle.vehicle_image = crop
                if check_image_size(crop, 64, 64):
                    with self._infer_lock:
                        p_boxes, p_scores, _ = self.plate_detector(crop)
                    if len(p_boxes) > 0:
                        best_p = int(np.argmax(p_scores))
                        px1, py1, px2, py2 = p_boxes[best_p]
                        vehicle.license_plate_bbox = np.array(
                            [px1 + ix1, py1 + iy1, px2 + ix1, py2 + iy1],
                            dtype=np.float32,
                        )
                        if self.ocr_reader is not None:
                            plate_crop = crop_expanded_plate((px1, py1, px2, py2), crop, expand_ratio=0.15)
                            self._observe_plate(session, vehicle, plate_crop)

                reid = getattr(self, "reid_manager", None)
                if reid is not None:
                    vehicle.global_id = reid.assign(
                        session.camera_id,
                        tid,
                        crop=crop if crop.size > 0 else None,
                        confirmed_plate=vehicle.confirmed_plate,
                        vehicle_type=vehicle.vehicle_type or None,
                    )

                session.vehicles[tid] = vehicle
                active_vehicles[tid] = vehicle

            retained = session.tracker.retained_track_ids
            for states in (session.vehicles, session.consensus, session.low_reads, session.pending_vlm):
                for expired in states.keys() - retained:
                    del states[expired]
            session.submitted_vlm.intersection_update(retained)
            session.published_tracks.intersection_update(retained)
            session.active_tracks = len(active_vehicles)
            return active_vehicles

    def _observe_plate(self, session: CameraSession, vehicle: Vehicle, crop: np.ndarray) -> None:
        if not crop.size or self.ocr_reader is None:
            return
        try:
            text, confidence = self.ocr_reader(crop)
        except Exception:
            logger.warning("alpr_ocr_failed", exc_info=True)
            text, confidence = "", 0.0
        vehicle.ocr_observed_frame = session.frame_count
        track_id = vehicle.track_id
        text_normalized = normalize_plate(text)
        if text_normalized and confidence > vehicle.ocr_conf and vehicle.confirmed_plate is None:
            vehicle.plate_number, vehicle.ocr_conf = text, confidence
        if track_id not in session.consensus:
            session.consensus[track_id] = PlateConsensus(session.vote_window)
        vote = session.consensus[track_id].observe(session.frame_count, text, confidence)
        if vote and vote.confirmed and (vote.stability_score, vote.confidence, vote.vote_count) > (
            vehicle.stability_score, vehicle.ocr_conf if vehicle.confirmed_plate else 0.0, vehicle.vote_count
        ):
            vehicle.confirmed_plate = vote.plate
            vehicle.plate_number = vote.plate
            vehicle.ocr_conf = vote.confidence
            vehicle.vote_count = vote.vote_count
            vehicle.stability_score = vote.stability_score

        threshold = self.fallback_threshold
        if threshold is None or track_id in session.submitted_vlm:
            return
        if confidence >= threshold or vehicle.ocr_conf >= threshold:
            session.low_reads.pop(track_id, None)
            session.pending_vlm.pop(track_id, None)
            return
        session.low_reads[track_id] = min(3, session.low_reads.get(track_id, 0) + 1)
        if session.low_reads[track_id] == 3:
            session.pending_vlm[track_id] = crop.copy()

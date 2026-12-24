"""FastAPI service for multi-camera vehicle detection, ByteTrack tracking, ALPR & VLM plate reading."""

from __future__ import annotations

import hmac
import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from traffic_alpr_vision import __version__
from traffic_alpr_vision.api import metrics
from traffic_alpr_vision.core.background import BackgroundWorker, deliver_telemetry
from traffic_alpr_vision.core.stream_worker import StreamWorker
from traffic_alpr_vision.core.plate_consensus import normalize_plate
from traffic_alpr_vision.core.tesseract_reader import read_plate
from traffic_alpr_vision.core.utils import check_legit_plate
from traffic_alpr_vision.core.history_store import PlateHistoryStore
from traffic_alpr_vision.core.session_manager import CameraSessionManager, OnnxEdgeALPRPipeline
from traffic_alpr_vision.tracking.reid import CrossCameraReIDManager, build_feature_extractor

_DEFAULT_CORS = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:7862,http://127.0.0.1:7862,http://localhost:7863,http://127.0.0.1:7863"
logger = logging.getLogger(__name__)


def _allowed_origins() -> list[str]:
    raw = os.environ.get("ALPR_CORS_ORIGINS", _DEFAULT_CORS)
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["http://localhost:3000"]


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def _json_mapping(name: str) -> dict[str, str]:
    values = json.loads(os.environ.get(name, "{}"))
    if not isinstance(values, dict) or any(not isinstance(v, str) or not v for v in values.values()):
        raise ValueError(f"{name} must be a JSON object mapping IDs to nonempty strings")
    return values


@asynccontextmanager
async def lifespan(_: FastAPI):
    _json_mapping("CAMERA_DISTRICT_MAP")
    workers = [
        StreamWorker(camera, source, _process_frame,
                     queue_size=int(os.environ.get("ALPR_STREAM_QUEUE_SIZE", "4")))
        for camera, source in _json_mapping("ALPR_STREAM_SOURCES").items()
    ]
    for worker in workers:
        worker.start()
    try:
        yield
    finally:
        for worker in workers:
            await run_in_threadpool(worker.stop)
        for name, worker in list(_background_workers.items()):
            await run_in_threadpool(worker.close)
            _background_workers.pop(name, None)


app = FastAPI(
    title="traffic-alpr-vision API",
    description=(
        "Multi-camera vehicle detection, ByteTrack-Lite tracking, "
        "Vietnamese ALPR, VLM fallback, and SQLite plate history API"
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

_traffic_service: Any | None = None
_onnx_pipeline: OnnxEdgeALPRPipeline | None = None
_reid_manager: CrossCameraReIDManager | None = None
_history_lock = threading.Lock()
_background_lock = threading.Lock()
_background_workers: dict[str, BackgroundWorker] = {}


def _history_enabled() -> bool:
    return os.environ.get("ALPR_PERSIST_HISTORY", "true").lower() == "true"


def _reid_enabled() -> bool:
    return os.environ.get("ALPR_REID_ENABLED", "true").lower() == "true"


def get_reid_manager() -> CrossCameraReIDManager | None:
    """Lazily initialize the optional cross-camera Global ID manager."""
    global _reid_manager
    if not _reid_enabled():
        return None
    if _reid_manager is None:
        with _service_lock:
            if _reid_manager is None:
                model_path = os.environ.get("ALPR_REID_MODEL", "").strip() or None
                extractor = build_feature_extractor(model_path=model_path)
                initial_counter = get_history_store().max_global_id_counter() if _history_enabled() else 0
                _reid_manager = CrossCameraReIDManager(
                    extractor=extractor,
                    similarity_threshold=float(os.environ.get("ALPR_REID_SIM_THRESHOLD", "0.68")),
                    min_transition_s=float(os.environ.get("ALPR_REID_MIN_TRANSITION_S", "0.0")),
                    max_transition_s=float(os.environ.get("ALPR_REID_MAX_TRANSITION_S", "120.0")),
                    plate_boost=float(os.environ.get("ALPR_REID_PLATE_BOOST", "0.35")),
                    initial_counter=initial_counter,
                )
    return _reid_manager


def _allocate_track_id(camera_id: str) -> int:
    return get_history_store().allocate_track_id(camera_id)


_session_manager = CameraSessionManager(
    ttl_seconds=float(os.environ.get("ALPR_CAMERA_TTL_S", "300")),
    max_sessions=int(os.environ.get("ALPR_MAX_CAMERAS", "64")),
    vote_window=int(os.environ.get("ALPR_VOTE_WINDOW", "7")),
    track_id_factory=_allocate_track_id if _history_enabled() else None,
)
_history_store: PlateHistoryStore | None = None
_rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("ALPR_RATE_LIMIT_RPM", "120")),
    window_seconds=60.0,
)
_service_lock = threading.RLock()


def get_history_store() -> PlateHistoryStore:
    global _history_store
    with _history_lock:
        if _history_store is None:
            db_path = os.environ.get("ALPR_HISTORY_DB", "data/alpr_history.db")
            _history_store = PlateHistoryStore(db_path)
    return _history_store


def _default_opts() -> SimpleNamespace:
    return SimpleNamespace(
        vehicle_weight=os.environ.get("VEHICLE_WEIGHT", "weights/vehicle/vehicle_detector.onnx"),
        plate_weight=os.environ.get("PLATE_WEIGHT", "weights/plate/license_plate_detector.onnx"),
        dsort_weight=os.environ.get("DSORT_WEIGHT", "weights/tracking/deepsort/ckpt.t7"),
        vconf=float(os.environ.get("VEHICLE_CONF", "0.5")),
        pconf=float(os.environ.get("PLATE_CONF", "0.25")),
        ocr_thres=float(os.environ.get("OCR_THRESHOLD", "0.9")),
        device=os.environ.get("ALPR_DEVICE", "auto"),
        tracker=os.environ.get("ALPR_TRACKER", "bytetrack"),
        deepsort=os.environ.get("USE_DEEPSORT", "false").lower() == "true",
        read_plate=True,
        lang=os.environ.get("LANG", "en"),
        backend=os.environ.get("ALPR_BACKEND", "onnx"),
    )


def get_onnx_pipeline() -> OnnxEdgeALPRPipeline:
    """Lazily load ONNX Runtime vehicle + license plate detectors."""
    global _onnx_pipeline
    if _onnx_pipeline is None:
        with _service_lock:
            if _onnx_pipeline is None:
                opts = _default_opts()
                v_path = Path(opts.vehicle_weight)
                p_path = Path(opts.plate_weight)
                if v_path.suffix == ".pt" and v_path.with_suffix(".onnx").is_file():
                    v_path = v_path.with_suffix(".onnx")
                if p_path.suffix == ".pt" and p_path.with_suffix(".onnx").is_file():
                    p_path = p_path.with_suffix(".onnx")
                ocr = os.environ.get("ALPR_OCR_BACKEND", "auto").lower()
                if ocr not in {"auto", "tesseract", "off"}:
                    raise ValueError("ALPR_OCR_BACKEND must be auto, tesseract or off")
                ocr_available = shutil.which(os.environ.get("ALPR_TESSERACT", "tesseract"))
                if ocr == "tesseract" and not ocr_available:
                    raise RuntimeError("Tesseract executable is unavailable")
                fallback = os.environ.get("ALPR_VLM_FALLBACK_ENABLED", "false").lower() == "true"
                threshold = float(os.environ.get("ALPR_VLM_FALLBACK_CONF", "0.75"))
                if not 0 <= threshold <= 1:
                    raise ValueError("ALPR_VLM_FALLBACK_CONF must be between 0 and 1")
                _onnx_pipeline = OnnxEdgeALPRPipeline(
                    str(v_path),
                    str(p_path),
                    vehicle_conf=opts.vconf,
                    plate_conf=opts.pconf,
                    providers=["CPUExecutionProvider"] if opts.device == "cpu" else None,
                    ocr_reader=read_plate if ocr != "off" and ocr_available else None,
                    fallback_threshold=threshold if fallback and _history_enabled() else None,
                    reid_manager=get_reid_manager(),
                )
    return _onnx_pipeline


def get_traffic_service() -> Any:
    """Lazily load full PyTorch/Ultralytics + PaddleOCR TrafficAnalysisService."""
    global _traffic_service
    if _traffic_service is None:
        with _service_lock:
            if _traffic_service is None:
                from traffic_alpr_vision.core.traffic_analysis import TrafficAnalysisService

                _traffic_service = TrafficAnalysisService(_default_opts())
    return _traffic_service


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key header when ALPR_API_KEY environment variable is configured."""
    expected = os.environ.get("ALPR_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def enforce_rate_limit(request: Request) -> None:
    """Per-IP sliding-window rate limit."""
    rpm = int(os.environ.get("ALPR_RATE_LIMIT_RPM", str(_rate_limiter.max_requests)))
    _rate_limiter.max_requests = rpm
    client_host = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(client_host):
        raise HTTPException(status_code=429, detail="Rate limit exceeded; retry later")


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class VehicleDetection(BaseModel):
    track_id: int
    global_id: str | None = None
    bbox: BoundingBox
    vehicle_type: str | None = None
    license_plate: str | None = None
    plate_bbox: BoundingBox | None = None
    confidence: float | None = None
    confirmed_plate: str | None = None
    vote_count: int = 0
    stability_score: float = 0.0


class PredictionResponse(BaseModel):
    camera_id: str = "default"
    detections: list[VehicleDetection]
    frame_count: int | None = None


class HealthResponse(BaseModel):
    status: str
    device: str
    models_loaded: bool
    active_cameras: int = 0


class VLMPlateResponse(BaseModel):
    camera_id: str
    model_id: str
    elapsed_ms: int
    raw_response: str
    parsed: dict[str, Any] | None = None


def _decode_image(contents: bytes, detail: str = "Invalid image file") -> np.ndarray:
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) if nparr.size > 0 else None
    if img is None:
        raise HTTPException(status_code=400, detail=detail)
    return img


def _serialize_vehicles(vehicles: dict[int, Any]) -> list[VehicleDetection]:
    detections: list[VehicleDetection] = []
    for track_id, vehicle in vehicles.items():
        x1, y1, x2, y2 = vehicle.bbox_xyxy
        plate_box = None
        if vehicle.license_plate_bbox is not None:
            px1, py1, px2, py2 = vehicle.license_plate_bbox
            plate_box = BoundingBox(x1=float(px1), y1=float(py1), x2=float(px2), y2=float(py2))
        detections.append(
            VehicleDetection(
                track_id=track_id,
                global_id=getattr(vehicle, "global_id", None),
                bbox=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                vehicle_type=vehicle.vehicle_type or None,
                license_plate=vehicle.plate_number or None,
                plate_bbox=plate_box,
                confidence=float(vehicle.ocr_conf) if vehicle.ocr_conf > 0 else None,
                confirmed_plate=vehicle.confirmed_plate,
                vote_count=vehicle.vote_count,
                stability_score=vehicle.stability_score,
            )
        )
    return detections


def _persist_detection(
    store: PlateHistoryStore, camera_id: str, det: VehicleDetection, *, source: str,
) -> tuple[int, bool]:
    return store.record_event(
        camera_id=camera_id, track_id=det.track_id, vehicle_type=det.vehicle_type,
        license_plate=det.license_plate, confidence=det.confidence, bbox=det.bbox.model_dump(),
        plate_bbox=det.plate_bbox.model_dump() if det.plate_bbox else None, source=source,
        vote_count=det.vote_count, stability_score=det.stability_score,
        confirmed_plate=det.confirmed_plate, global_id=det.global_id, tracked=source == "stream",
        min_vlm_override_confidence=float(os.environ.get("ALPR_VLM_FALLBACK_CONF", "0.75")),
    )


def _worker(name: str) -> BackgroundWorker:
    with _background_lock:
        if name not in _background_workers:
            _background_workers[name] = BackgroundWorker(name, int(os.environ.get("ALPR_BACKGROUND_QUEUE", "32")))
        return _background_workers[name]


def _verify_with_vlm(store: PlateHistoryStore, event_id: int, crop: np.ndarray, threshold: float) -> None:
    from traffic_alpr_vision.vlm.ollama_model import get_vlm, prepare_image_bytes

    try:
        ok, encoded = cv2.imencode(".jpg", crop)
        if not ok:
            raise ValueError("Invalid plate crop")
        result = get_vlm().generate(
            prepare_image_bytes(encoded.tobytes()), timeout=int(os.environ.get("ALPR_VLM_TIMEOUT_S", "5"))
        )
        parsed = json.loads(result.text)
        plate = normalize_plate(str(parsed.get("license_plate") or "")) if isinstance(parsed, dict) else ""
        if not plate or not check_legit_plate(plate):
            metrics.vlm.labels("unreadable").inc()
            return
        updated = store.verify_with_vlm(event_id, plate, threshold)
        metrics.vlm.labels("updated" if updated else "superseded").inc()
    except Exception:
        metrics.vlm.labels("failed").inc()
        logger.warning("alpr_vlm_verification_failed", extra={"event_id": event_id})


def _publish_traffic(camera_id: str, new_tracks: list[VehicleDetection]) -> None:
    url = os.environ.get("TWIN_INGEST_URL", "")
    if not new_tracks or not url:
        return
    district = _json_mapping("CAMERA_DISTRICT_MAP").get(camera_id)
    if not district:
        return
    timestamp = datetime.now(timezone.utc).isoformat()
    rows = [{
        "ts": timestamp, "device_id": camera_id, "district": district, "sensor_type": "traffic_flow",
        "value": len(new_tracks), "status": "ok",
        "metrics": {
            "event_id": str(uuid.uuid4()),
            "unit": "vehicles",
            "track_ids": [det.track_id for det in new_tracks],
            "vehicle_types": [det.vehicle_type for det in new_tracks],
        },
    }]
    _worker("twin-webhook").submit(partial(deliver_telemetry, url, os.environ.get("TWIN_INTERNAL_KEY", ""), rows))


def _process_frame(camera_id: str, frame: np.ndarray) -> PredictionResponse:
    session = _session_manager.get_or_create(camera_id)
    pipeline = get_onnx_pipeline()
    with session.lock:
        with metrics.inference.time():
            vehicles = pipeline.process_session_frame(session, frame)
        if getattr(pipeline, "reid_manager", None) is None:
            reid = get_reid_manager()
            if reid is not None:
                h, w = frame.shape[:2]
                for tid, vehicle in vehicles.items():
                    crop = vehicle.vehicle_image
                    if crop is None and vehicle.bbox_xyxy is not None:
                        x1, y1, x2, y2 = vehicle.bbox_xyxy
                        crop = frame[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))]
                    vehicle.global_id = reid.assign(
                        session.camera_id,
                        tid,
                        crop=crop if crop is not None and crop.size > 0 else None,
                        confirmed_plate=vehicle.confirmed_plate,
                        vehicle_type=vehicle.vehicle_type or None,
                    )
        dets = _serialize_vehicles(vehicles)
        new_tracks: list[VehicleDetection] = []
        store = get_history_store() if dets and _history_enabled() else None
        for det in dets:
            if vehicles[det.track_id].ocr_observed_frame == session.frame_count:
                metrics.consensus.labels(str(bool(det.confirmed_plate)).lower()).inc()
            if store is None:
                if det.track_id not in session.published_tracks:
                    new_tracks.append(det)
                    session.published_tracks.add(det.track_id)
                continue
            event_id, created = _persist_detection(store, session.camera_id, det, source="stream")
            if created:
                new_tracks.append(det)
            crop = session.pending_vlm.pop(det.track_id, None)
            if crop is not None and pipeline.fallback_threshold is not None:
                submitted = _worker("ollama-vlm").submit(
                    partial(_verify_with_vlm, store, event_id, crop, pipeline.fallback_threshold)
                )
                metrics.vlm.labels("queued" if submitted else "dropped").inc()
                if submitted:
                    session.submitted_vlm.add(det.track_id)
        _publish_traffic(session.camera_id, new_tracks)
        return PredictionResponse(camera_id=session.camera_id, detections=dets, frame_count=session.frame_count)


@app.middleware("http")
async def observe_http(request: Request, call_next):
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        metrics.requests.labels(request.method, route, status).inc()
        logger.info(json.dumps({"event": "http_request", "method": request.method,
                                "route": route, "status": status,
                                "duration_ms": round((time.perf_counter() - started) * 1000, 2)}))


@app.get("/metrics", dependencies=[Depends(verify_api_key)], include_in_schema=False)
def get_metrics() -> Response:
    metrics.active_cameras.set(len(_session_manager.list_sessions()))
    return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/", response_model=dict)
async def root() -> dict[str, Any]:
    return {
        "service": "traffic-alpr-vision",
        "version": __version__,
        "endpoints": {
            "/health": "Health check",
            "/predict/image": "Process single image (POST)",
            "/predict/frame": "Process video frame with isolated per-camera ByteTrack tracking (POST)",
            "/predict/vlm-plate": "Analyze vehicle/plate crop via Ollama VLM fallback (POST)",
            "/history": "Query SQLite plate detection history (GET)",
            "/cameras": "List active camera tracker sessions (GET)",
            "/reset": "Reset tracker state for a camera_id or all cameras (POST)",
            "/config": "Show active configuration (GET)",
            "/metrics": "Prometheus metrics (GET)",
        },
    }


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    models_loaded = _onnx_pipeline is not None or _traffic_service is not None
    device = (
        str(_traffic_service.opts.device)
        if _traffic_service is not None
        else os.environ.get("ALPR_DEVICE", "auto")
    )
    return HealthResponse(
        status="healthy",
        device=device,
        models_loaded=models_loaded,
        active_cameras=len(_session_manager.list_sessions()),
    )


@app.post(
    "/predict/image",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def predict_image(
    file: UploadFile = File(...),
    camera_id: str = Query(default="single-image"),
) -> PredictionResponse:
    img = _decode_image(await file.read(), "Invalid image file")
    try:
        service = get_traffic_service()
        with _service_lock:
            service.reset()
            service.process_frame(img)
            dets = _serialize_vehicles(service.vehicles)
        if dets and _history_enabled():
            store = get_history_store()
            for det in dets:
                _persist_detection(store, camera_id, det, source="image")
        return PredictionResponse(camera_id=camera_id, detections=dets)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("alpr_image_processing_failed")
        raise HTTPException(status_code=500, detail="Image processing failed") from exc


@app.post(
    "/predict/frame",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def predict_frame(
    file: UploadFile = File(...),
    camera_id: str = Query(default="default", description="Camera stream identifier for tracker isolation"),
    frame_number: int | None = Query(default=None),
) -> PredictionResponse:
    frame = _decode_image(await file.read(), "Invalid frame")
    try:
        prediction = await run_in_threadpool(_process_frame, camera_id, frame)
        if frame_number is not None:
            prediction.frame_count = frame_number
        return prediction
    except HTTPException:
        raise
    except (FileNotFoundError, RuntimeError) as exc:
        logger.exception("alpr_inference_unavailable")
        raise HTTPException(status_code=503, detail="Frame inference unavailable") from exc
    except Exception as exc:
        logger.exception("alpr_frame_processing_failed")
        raise HTTPException(status_code=500, detail="Frame processing failed") from exc


@app.post(
    "/predict/vlm-plate",
    response_model=VLMPlateResponse,
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def predict_vlm_plate(
    file: UploadFile = File(...),
    camera_id: str = Query(default="vlm-fallback"),
    prompt: str | None = Query(default=None),
) -> VLMPlateResponse:
    raw_bytes = await file.read()
    _decode_image(raw_bytes, "Invalid image file")
    try:
        from traffic_alpr_vision.vlm.ollama_model import get_vlm, prepare_image_bytes

        prepared = prepare_image_bytes(raw_bytes)
        result = await run_in_threadpool(get_vlm().generate, prepared, prompt=prompt)
    except RuntimeError as exc:
        logger.warning("alpr_manual_vlm_unavailable")
        raise HTTPException(status_code=503, detail="Ollama inference unavailable") from exc
    except Exception as exc:
        logger.warning("alpr_manual_vlm_failed")
        raise HTTPException(status_code=500, detail="VLM processing failed") from exc

    parsed: dict[str, Any] | None = None
    try:
        candidate = json.loads(result.text)
        if isinstance(candidate, dict):
            parsed = candidate
    except json.JSONDecodeError:
        parsed = None

    if _history_enabled() and parsed and parsed.get("license_plate") and str(parsed["license_plate"]).lower() != "unknown":
        get_history_store().record(
            camera_id=camera_id,
            track_id=0,
            vehicle_type=str(parsed.get("vehicle_type") or "") or None,
            license_plate=str(parsed["license_plate"]),
            confidence=None,
            source="vlm",
            tracked=False,
        )

    return VLMPlateResponse(
        camera_id=camera_id,
        model_id=result.model_id,
        elapsed_ms=result.elapsed_ms,
        raw_response=result.text,
        parsed=parsed,
    )


@app.get(
    "/history",
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)
async def get_history(
    camera_id: str | None = Query(default=None),
    plate: str | None = Query(default=None),
    global_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    store = get_history_store()
    events = store.query(camera_id=camera_id, plate=plate, global_id=global_id, limit=limit)
    return {"count": len(events), "stats": store.stats(), "events": events}


@app.get(
    "/cameras",
    dependencies=[Depends(verify_api_key)],
)
async def list_cameras() -> dict[str, Any]:
    sessions = _session_manager.list_sessions()
    return {"active_cameras": len(sessions), "sessions": sessions}


@app.post(
    "/reset",
    dependencies=[Depends(verify_api_key)],
)
async def reset_tracker(camera_id: str | None = Query(default=None)) -> dict[str, Any]:
    cleared = _session_manager.reset(camera_id=camera_id)
    if _reid_manager is not None:
        _reid_manager.reset(camera_id=camera_id)
    if _traffic_service is not None and camera_id is None:
        with _service_lock:
            _traffic_service.reset()
    return {
        "status": "success",
        "cleared_cameras": cleared,
        "message": f"Reset tracker for camera '{camera_id}'" if camera_id else "Reset all camera trackers",
    }


@app.get("/config")
async def get_config() -> dict[str, Any]:
    opts = _traffic_service.opts if _traffic_service is not None else _default_opts()
    return {
        "vehicle_weight": opts.vehicle_weight,
        "plate_weight": opts.plate_weight,
        "device": str(opts.device),
        "vehicle_confidence": opts.vconf,
        "plate_confidence": opts.pconf,
        "ocr_threshold": opts.ocr_thres,
        "tracker": getattr(opts, "tracker", "bytetrack"),
        "backend": getattr(opts, "backend", "onnx"),
        "use_deepsort": opts.deepsort,
        "read_plate": opts.read_plate,
        "language": opts.lang,
        "reid_enabled": _reid_enabled(),
        "auth_enabled": bool(os.environ.get("ALPR_API_KEY", "").strip()),
        "rate_limit_rpm": int(os.environ.get("ALPR_RATE_LIMIT_RPM", str(_rate_limiter.max_requests))),
    }


def main() -> None:
    import uvicorn

    uvicorn.run(
        "traffic_alpr_vision.api.app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "7862")),
        log_level="info",
    )


if __name__ == "__main__":
    main()

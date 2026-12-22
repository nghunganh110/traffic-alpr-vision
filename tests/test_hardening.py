"""Track, integration boundary and observability regression tests."""
from __future__ import annotations

import io
import json
import sqlite3
import threading
from urllib.error import URLError

import cv2
import numpy as np
from fastapi.testclient import TestClient

from traffic_alpr_vision.api import app as api
from traffic_alpr_vision.core import background
from traffic_alpr_vision.core.history_store import PlateHistoryStore
from traffic_alpr_vision.core.plate_consensus import PlateConsensus
from traffic_alpr_vision.core.session_manager import CameraSessionManager, OnnxEdgeALPRPipeline
from traffic_alpr_vision.core.stream_worker import StreamWorker
from traffic_alpr_vision.vlm import ollama_model


def test_consensus_recovers_characters_and_expires_old_votes():
    voting = PlateConsensus(window=7)
    voting.observe(1, "30A-123.46", 0.8)
    voting.observe(2, "30A-123.55", 0.8)
    voting.observe(3, "30A-128.45", 0.8)
    vote = voting.observe(4, "30A-123.45", 0.9)
    assert vote.plate == "30A12345"
    assert vote.confirmed and vote.vote_count == 3
    assert .55 < vote.stability_score < 1
    assert voting.observe(11, "", 0) is None


def test_sqlite_legacy_migration_and_durable_track_ids(tmp_path):
    path = tmp_path / "events.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE plate_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL, vehicle_type TEXT, license_plate TEXT, confidence REAL,
                bbox_json TEXT, plate_bbox_json TEXT, source TEXT NOT NULL
            );
            INSERT INTO plate_events(timestamp, camera_id, track_id, license_plate, confidence, source)
            VALUES ('first', 'cam', 1, '30A12311', .30, 'stream'),
                   ('later', 'cam', 1, '30A12345', .85, 'stream'),
                   ('image', 'cam', 1, '30A12399', .6, 'image');
        """)
    store = PlateHistoryStore(path)
    rows = store.query(camera_id="cam")
    assert len(rows) == 2
    assert store.query(plate="30A-123.45")[0]["license_plate"] == "30A12345"
    event_id, inserted = store.record_event(camera_id="cam", track_id=1, license_plate="30A12347", confidence=.45)
    assert not inserted and event_id == 2
    assert store.record(camera_id="cam", track_id=1, license_plate="30A12348",
                        confidence=.9, confirmed_plate="30A12348", vote_count=3, stability_score=.9) == 2
    assert store.query(plate="30A12348")[0]["vote_count"] == 3
    assert store.allocate_track_id("cam") == 2
    assert store.allocate_track_id("other") == 1
    store.close()
    reopened = PlateHistoryStore(path)
    assert reopened.allocate_track_id("cam") == 3
    reopened.close()


def test_stream_worker_keeps_latest_frames_when_consumer_is_busy(monkeypatch):
    started = threading.Event()
    drained = threading.Event()
    frames = []
    capture = iter(range(6))

    class FakeCapture:
        def __init__(self, _source):
            pass

        def isOpened(self):
            return True

        def read(self):
            frame = next(capture, None)
            if frame == 1:
                assert started.wait(5)
            return (frame is not None, np.array([frame]))

        def release(self):
            drained.set()

    def process(camera_id, frame):
        assert camera_id == "file"
        frames.append(int(frame[0]))
        if len(frames) == 1:
            started.set()
            assert drained.wait(5)

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    worker = StreamWorker("file", "sample.avi", process, queue_size=2)
    worker.start()
    worker.join(timeout=6)
    assert worker.buffer.dropped == 3
    assert frames == [0, 4, 5]


def test_frame_vlm_webhook_metrics_and_camera_isolation(tmp_path, monkeypatch):
    store = PlateHistoryStore(tmp_path / "events.sqlite")
    calls = []
    attempted = threading.Event()
    release = threading.Event()
    ollama_finished = threading.Event()

    def twin_request(request, timeout):
        calls.append((json.loads(request.data), request.get_header("X-internal-key"), timeout))
        if len(calls) == 1:
            attempted.set()
            raise URLError("transient")
        return io.BytesIO(b"{}")

    def ollama_request(request, timeout):
        assert request.full_url.endswith("/api/generate")
        assert json.loads(request.data)["images"]
        assert release.wait(5)
        ollama_finished.set()
        return io.BytesIO(json.dumps({"response": json.dumps({"license_plate": "30A-123.45"})}).encode())

    def detector(_frame):
        return np.array([[0, 0, 90, 90]]), np.array([0.95]), np.array([0])

    def plate_detector(_crop):
        return np.array([[10.3, 50.1, 70.7, 75.5]], dtype=np.float32), np.array([0.95]), np.array([0])

    pipeline = OnnxEdgeALPRPipeline.__new__(OnnxEdgeALPRPipeline)
    pipeline.vehicle_detector = detector
    pipeline.plate_detector = plate_detector
    pipeline.ocr_reader = lambda _image: ("30A12346", .5)
    pipeline.adaptive_preprocess = False
    pipeline._infer_lock = threading.Lock()
    pipeline.fallback_threshold = .75

    monkeypatch.setattr(background, "urlopen", twin_request)
    monkeypatch.setattr(ollama_model, "urlopen", ollama_request)
    monkeypatch.setattr(api, "get_onnx_pipeline", lambda: pipeline)
    monkeypatch.setattr(api, "_history_store", store)
    monkeypatch.setattr(api, "_session_manager", CameraSessionManager(
        track_id_factory=store.allocate_track_id
    ))
    monkeypatch.setenv("TWIN_INGEST_URL", "http://twin/ingest/telemetry")
    monkeypatch.setenv("TWIN_INTERNAL_KEY", "test-key")
    monkeypatch.setenv("CAMERA_DISTRICT_MAP", '{"a":"district-1"}')
    monkeypatch.setenv("ALPR_API_KEY", "api-test-key")
    monkeypatch.setenv("ALPR_RATE_LIMIT_RPM", "120")
    monkeypatch.setattr(api, "_rate_limiter", api.SlidingWindowRateLimiter())
    _, frame = cv2.imencode(".jpg", np.zeros((120, 120, 3), dtype=np.uint8))
    headers = {"X-API-Key": "api-test-key"}
    files = {"file": ("frame.jpg", frame.tobytes(), "image/jpeg")}

    with TestClient(api.app) as client:
        try:
            for _ in range(3):
                result = client.post("/predict/frame?camera_id=a", files=files, headers=headers)
                assert result.status_code == 200
            assert result.json()["detections"][0]["confirmed_plate"] == "30A12346"
            assert store.query()[0]["source"] == "stream"
            assert attempted.wait(2)
            release.set()
            assert ollama_finished.wait(2)
            api._background_workers["ollama-vlm"].jobs.join()
            api._background_workers["twin-webhook"].jobs.join()
            assert len(calls) == 2 and calls[0] == calls[1]
            rows, key, timeout = calls[0]
            assert key == "test-key" and timeout == 1.0
            assert rows[0]["device_id"] == "a" and rows[0]["district"] == "district-1"
            assert rows[0]["sensor_type"] == "traffic_flow"
            assert rows[0]["metrics"]["track_ids"] == [1] and rows[0]["value"] == 1
            assert client.post("/predict/frame?camera_id=a", files=files, headers=headers).status_code == 200
            events = client.get("/history?camera_id=a", headers=headers).json()["events"]
            assert len(events) == 1 and events[0]["source"] == "vlm_auto"
            assert events[0]["license_plate"] == "30A12345"
            assert client.get("/metrics").status_code == 401
            report = client.get("/metrics", headers=headers).text
            for name in ("alpr_http_requests_total", "alpr_inference_duration_seconds_bucket",
                         "alpr_active_cameras", "alpr_ocr_consensus_observations_total",
                         "alpr_vlm_fallback_total"):
                assert name in report
            assert client.post("/reset?camera_id=a", headers=headers).status_code == 200
            next_frame = client.post("/predict/frame?camera_id=a", files=files, headers=headers)
            assert next_frame.json()["detections"][0]["track_id"] == 2
        finally:
            release.set()
    store.close()


def test_gemini_openai_compat_vlm_adapter(monkeypatch):
    captured = []

    def fake_urlopen(request, timeout):
        captured.append((request.full_url, request.get_header("Authorization"), json.loads(request.data), timeout))
        return io.BytesIO(json.dumps({
            "choices": [{
                "message": {
                    "content": '```json\n{"vehicle_type":"car","vehicle_color":"white","license_plate":"30A-123.45"}\n```'
                }
            }]
        }).encode("utf-8"))

    monkeypatch.setenv("VLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    monkeypatch.delenv("VLM_MODEL_ID", raising=False)
    monkeypatch.delenv("VLM_BASE_URL", raising=False)
    monkeypatch.setattr(ollama_model, "urlopen", fake_urlopen)

    vlm = ollama_model.get_vlm()
    assert vlm.provider == "gemini"
    assert vlm.model_id == "gemini-2.5-flash"
    assert vlm.is_available() is True

    result = vlm.generate(b"\xff\xd8\xffdemo", timeout=15)
    assert json.loads(result.text)["license_plate"] == "30A-123.45"
    url, auth, body, timeout = captured[0]
    assert url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert auth == "Bearer gem-test-key"
    assert body["model"] == "gemini-2.5-flash"
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert timeout == 15

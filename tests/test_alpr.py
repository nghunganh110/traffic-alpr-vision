"""Comprehensive tests for traffic-alpr-vision: ONNX detectors, ByteTrack-Lite, multi-camera sessions, SQLite history, VLM, security, and OCR eval."""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from traffic_alpr_vision import (
    ByteTrackLite,
    CameraSessionManager,
    OnnxEdgeALPRPipeline,
    PlateHistoryStore,
    Vehicle,
    YOLOv8,
    __version__,
    check_legit_plate,
    crop_expanded_plate,
)
from traffic_alpr_vision.api import app as api_module
from traffic_alpr_vision.api.app import app
from traffic_alpr_vision.detectors.yolo.utils import nms, xywh2xyxy
from traffic_alpr_vision.vlm.ollama_model import VLMResult

ROOT = Path(__file__).resolve().parent.parent
DEMO_IMG = ROOT / "data" / "assets" / "demo.jpg"
VEHICLE_ONNX = ROOT / "weights" / "vehicle" / "vehicle_detector.onnx"
PLATE_ONNX = ROOT / "weights" / "plate" / "license_plate_detector.onnx"

sys.path.insert(0, str(ROOT))
from eval.eval_alpr import (  # noqa: E402
    character_error_rate,
    evaluate_ocr_suite,
    format_vn_plate_only,
    levenshtein_distance,
    normalize_vn_plate,
)
from traffic_alpr_vision.core.preprocessing import enhance_frame_adaptive


def test_vietnamese_plate_regex_and_3tier_postproc() -> None:
    assert check_legit_plate("30A-123.45") is True
    assert check_legit_plate("51F-888.88") is True
    assert check_legit_plate("29E1-456.78") is True
    assert check_legit_plate("NOT_A_PLATE") is False

    # Tier 2 (format only) vs Tier 3 (confusion repair)
    assert format_vn_plate_only("29E1\n456.78") == "29E1-456.78"
    assert format_vn_plate_only("3OA-1O5.BB") == "3OA-1O5.BB"
    assert normalize_vn_plate("3OA-1O5.BB") == "30A-105.88"
    assert levenshtein_distance("30A12345", "30A12345") == 0
    assert character_error_rate("30A-123.45", "30A-123.45") == 0.0
    assert character_error_rate("3OA-123.45", "30A-123.45") == pytest.approx(1 / 8)

    ocr_report = evaluate_ocr_suite()
    assert ocr_report["total_samples"] == 150
    hard = ocr_report["by_category"]["hard_conditions"]
    # Format-only barely moves hard confusions; position-aware VN repair delivers massive gain
    assert hard["vn_confusion_repaired"]["exact_plate_accuracy"] > hard["format_only"]["exact_plate_accuracy"] + 0.5
    assert ocr_report["overall"]["vn_confusion_repaired"]["cer"] < ocr_report["overall"]["raw_exact"]["cer"]


def test_adaptive_preprocessing_triggers_only_on_degraded_frames() -> None:
    clean = cv2.imread(str(DEMO_IMG))
    assert clean is not None
    _, diag_clean = enhance_frame_adaptive(clean)
    assert diag_clean.applied_low_light is False and diag_clean.applied_sharpen is False

    dark = (clean.astype(np.float32) * 0.18).astype(np.uint8)
    fixed_dark, diag_dark = enhance_frame_adaptive(dark)
    assert diag_dark.applied_low_light is True
    assert float(np.mean(fixed_dark)) > float(np.mean(dark)) * 2.0


def test_crop_expanded_plate_bounds() -> None:
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = crop_expanded_plate((5, 5, 40, 25), img, expand_ratio=0.2)
    assert crop.shape[0] > 20 and crop.shape[1] > 35


def test_yolo_geometry_helpers() -> None:
    boxes = xywh2xyxy(np.array([[50.0, 50.0, 20.0, 40.0]]))
    np.testing.assert_allclose(boxes, [[40.0, 30.0, 60.0, 70.0]])

    cand = np.array([[0, 0, 50, 50], [2, 2, 51, 51], [100, 100, 150, 150]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    kept = nms(cand, scores, iou_threshold=0.5)
    assert list(kept) == [0, 2]


def test_bytetrack_lite_preserves_id_through_low_conf_frame() -> None:
    tracker = ByteTrackLite(track_thresh=0.5, low_thresh=0.1, match_thresh=0.3, low_match_thresh=0.2)

    # Frame 1: high-confidence detection creates track 1
    out1 = tracker.update(np.array([[100, 100, 200, 200, 0.85]], dtype=np.float32))
    assert out1.shape == (1, 5)
    tid1 = int(out1[0, 4])

    # Frame 2: confidence drops to 0.22 (occlusion/blur) -> Stage 2 ByteTrack keeps same ID!
    out2 = tracker.update(np.array([[106, 102, 206, 202, 0.22]], dtype=np.float32))
    assert out2.shape == (1, 5)
    assert int(out2[0, 4]) == tid1

    # Frame 3: high confidence returns -> same track ID maintained
    out3 = tracker.update(np.array([[112, 104, 212, 204, 0.91]], dtype=np.float32))
    assert int(out3[0, 4]) == tid1


def test_kalman_bytetrack_survives_4_frame_full_occlusion_fast_vehicle() -> None:
    """Fast vehicle moving +30 px/frame disappears for 4 frames (IoU with last seen box = 0);
    Kalman constant-velocity prediction projects it forward and preserves exact track_id."""
    tracker = ByteTrackLite(track_thresh=0.5, low_thresh=0.1, match_thresh=0.25, max_age=10)

    # Establish velocity over 4 visible frames: vx = +30 px/frame
    tid = None
    for f in range(4):
        x1 = 100.0 + f * 30.0
        out = tracker.update(np.array([[x1, 100.0, x1 + 80.0, 180.0, 0.92]], dtype=np.float32))
        assert len(out) == 1
        tid = int(out[0, 4])
    assert tid == 1

    # Complete occlusion for 4 consecutive frames (0 detections)
    for _ in range(4):
        out_empty = tracker.update(np.empty((0, 5), dtype=np.float32))
        assert len(out_empty) == 0

    # Vehicle reappears at frame 8: x1 = 100 + 8*30 = 340 (ZERO overlap with frame 3 box [190..270])
    reappear = np.array([[340.0, 100.0, 420.0, 180.0, 0.90]], dtype=np.float32)
    out_back = tracker.update(reappear)
    assert len(out_back) == 1
    assert int(out_back[0, 4]) == tid


def test_multi_camera_session_isolation_concurrent() -> None:
    manager = CameraSessionManager(ttl_seconds=60.0, max_sessions=16)

    def _run_camera(cam_id: str, x_offset: float) -> list[int]:
        ids: list[int] = []
        sess = manager.get_or_create(cam_id)
        for step in range(5):
            box = np.array([[x_offset + step * 3, 50, x_offset + 80 + step * 3, 150, 0.9]], dtype=np.float32)
            with sess.lock:
                sess.frame_count += 1
                tracked = sess.tracker.update(box)
                ids.append(int(tracked[0, 4]))
        return ids

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        f1 = pool.submit(_run_camera, "cam_north", 10.0)
        f2 = pool.submit(_run_camera, "cam_south", 300.0)
        ids_north = f1.result()
        ids_south = f2.result()

    # Each camera maintains its own independent track ID sequence starting at 1
    assert ids_north == [1, 1, 1, 1, 1]
    assert ids_south == [1, 1, 1, 1, 1]
    sessions = {s["camera_id"]: s for s in manager.list_sessions()}
    assert sessions["cam_north"]["frame_count"] == 5
    assert sessions["cam_south"]["frame_count"] == 5

    # Resetting one camera must not reset the other
    manager.reset("cam_north")
    sessions_after = {s["camera_id"]: s for s in manager.list_sessions()}
    assert sessions_after["cam_north"]["frame_count"] == 0
    assert sessions_after["cam_south"]["frame_count"] == 5


def test_sqlite_plate_history_store(tmp_path: Path) -> None:
    store = PlateHistoryStore(tmp_path / "alpr.db")
    try:
        store.record(
            camera_id="cam_01",
            track_id=1,
            vehicle_type="car",
            license_plate="30A-123.45",
            confidence=0.95,
            bbox={"x1": 1, "y1": 2, "x2": 3, "y2": 4},
        )
        store.record(
            camera_id="cam_02",
            track_id=3,
            vehicle_type="truck",
            license_plate="51F-888.88",
            confidence=0.91,
        )

        assert len(store.query(camera_id="cam_01")) == 1
        assert store.query(plate="51f")[0]["license_plate"] == "51F-888.88"
        stats = store.stats()
        assert stats["total_events"] == 2
        assert stats["unique_plates"] == 2
        assert stats["cameras_seen"] == 2
    finally:
        store.close()


def test_real_onnx_vehicle_and_plate_detectors_on_demo_image() -> None:
    img = cv2.imread(str(DEMO_IMG))
    assert img is not None

    veh_det = YOLOv8(str(VEHICLE_ONNX), conf_thres=0.4, iou_thres=0.5)
    assert veh_det.input_width == 640 and veh_det.input_height == 640
    v_boxes, v_scores, _ = veh_det(img)
    assert len(v_boxes) >= 1 and float(v_scores[0]) > 0.5

    plate_det = YOLOv8(str(PLATE_ONNX), conf_thres=0.25, iou_thres=0.5)
    p_boxes, p_scores, _ = plate_det(img)
    assert len(p_boxes) >= 1 and float(p_scores[0]) > 0.4


def test_fastapi_endpoints_security_multicam_history_and_vlm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPR_HISTORY_DB", str(tmp_path / "api_history.db"))
    monkeypatch.delenv("ALPR_API_KEY", raising=False)
    monkeypatch.setenv("ALPR_RATE_LIMIT_RPM", "120")
    api_module._history_store = PlateHistoryStore(tmp_path / "api_history.db")
    api_module._rate_limiter.reset()
    api_module._session_manager.reset()

    client = TestClient(app)
    assert client.get("/").json()["version"] == __version__
    assert client.get("/health").json()["status"] == "healthy"
    assert "tracker" in client.get("/config").json()

    # Invalid image bytes must return HTTP 400
    bad = client.post("/predict/image", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert bad.status_code == 400

    # Mock TrafficAnalysisService for /predict/image
    fake_vehicle = Vehicle(track_id=7, bbox_xyxy=[10.0, 20.0, 110.0, 220.0], vehicle_type="car")
    fake_vehicle.plate_number = "30A-123.45"
    fake_vehicle.ocr_conf = 0.96
    fake_vehicle.license_plate_bbox = [30.0, 150.0, 90.0, 180.0]

    fake_service = MagicMock()
    fake_service.vehicles = {7: fake_vehicle}
    fake_service.opts = SimpleNamespace(device="cpu")

    ok, encoded = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    with patch("traffic_alpr_vision.api.app.get_traffic_service", return_value=fake_service):
        resp = client.post(
            "/predict/image?camera_id=gate_a",
            files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
        )
    assert resp.status_code == 200
    assert resp.json()["detections"][0]["license_plate"] == "30A-123.45"

    # History endpoint recorded the detection
    hist = client.get("/history?camera_id=gate_a").json()
    assert hist["count"] == 1
    assert hist["events"][0]["license_plate"] == "30A-123.45"

    # Real ONNX pipeline on /predict/frame with isolated camera_id
    demo_bytes = DEMO_IMG.read_bytes()
    real_pipeline = OnnxEdgeALPRPipeline(str(VEHICLE_ONNX), str(PLATE_ONNX), vehicle_conf=0.4, plate_conf=0.25)
    with patch("traffic_alpr_vision.api.app.get_onnx_pipeline", return_value=real_pipeline):
        r_cam = client.post(
            "/predict/frame?camera_id=highway_cam_1",
            files={"file": ("demo.jpg", demo_bytes, "image/jpeg")},
        )
    assert r_cam.status_code == 200
    body = r_cam.json()
    assert body["camera_id"] == "highway_cam_1"
    assert len(body["detections"]) >= 1
    assert any(c["camera_id"] == "highway_cam_1" for c in client.get("/cameras").json()["sessions"])

    # VLM endpoint integration with mocked OllamaVLM
    fake_vlm = MagicMock()
    fake_vlm.generate.return_value = VLMResult(
        text=json.dumps({"vehicle_type": "car", "vehicle_color": "white", "license_plate": "51F-888.88"}),
        raw_text="{}",
        elapsed_ms=145,
        model_id="qwen3.5:0.8b",
        prompt="p",
        max_new_tokens=80,
        ollama_host="http://127.0.0.1:11434",
    )
    with patch("traffic_alpr_vision.vlm.ollama_model.get_vlm", return_value=fake_vlm):
        vlm_resp = client.post(
            "/predict/vlm-plate?camera_id=cam_vlm",
            files={"file": ("plate.jpg", encoded.tobytes(), "image/jpeg")},
        )
    assert vlm_resp.status_code == 200
    assert vlm_resp.json()["parsed"]["license_plate"] == "51F-888.88"

    # API key auth enforcement
    monkeypatch.setenv("ALPR_API_KEY", "super-secret-key")
    assert client.get("/history").status_code == 401
    assert client.get("/history", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/history", headers={"X-API-Key": "super-secret-key"}).status_code == 200

    # Rate limiter enforcement
    monkeypatch.setenv("ALPR_RATE_LIMIT_RPM", "2")
    api_module._rate_limiter.reset()
    assert client.get("/history", headers={"X-API-Key": "super-secret-key"}).status_code == 200
    assert client.get("/history", headers={"X-API-Key": "super-secret-key"}).status_code == 200
    assert client.get("/history", headers={"X-API-Key": "super-secret-key"}).status_code == 429

    api_module._history_store.close()
    api_module._history_store = None

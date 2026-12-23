"""Unit and integration tests for Cross-Camera ReID, SQLite global_id migration, MOT eval & edge benchmark."""

from __future__ import annotations

import sqlite3
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from traffic_alpr_vision.api import app as api
from traffic_alpr_vision.core.history_store import PlateHistoryStore
from traffic_alpr_vision.core.session_manager import CameraSessionManager, OnnxEdgeALPRPipeline
from traffic_alpr_vision.tracking.reid import (
    CrossCameraReIDManager,
    LightweightAppearanceExtractor,
    cosine_similarity,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_edge import _probe_tensorrt
from eval.eval_tracking import (
    MOTBox,
    evaluate_cross_camera_global_ids,
    evaluate_mot_sequence,
    evaluate_reid_retrieval,
    load_mot_file,
    run_builtin_fixture,
    run_mot_file_eval,
)


def _solid_car_crop(body_bgr: tuple[int, int, int], accent_bgr: tuple[int, int, int]) -> np.ndarray:
    img = np.full((96, 128, 3), (70, 70, 70), dtype=np.uint8)
    cv2.rectangle(img, (12, 12), (116, 84), body_bgr, -1)
    cv2.rectangle(img, (16, 52), (112, 66), accent_bgr, -1)
    return img


def test_reid_cross_camera_appearance_and_spatiotemporal_window() -> None:
    manager = CrossCameraReIDManager(
        extractor=LightweightAppearanceExtractor(),
        similarity_threshold=0.70,
        min_transition_s=5.0,
        max_transition_s=60.0,
    )
    red_car = _solid_car_crop((30, 35, 210), (220, 220, 220))
    blue_car = _solid_car_crop((215, 90, 25), (30, 30, 30))

    gid_red_cam1 = manager.assign("cam_north", 1, crop=red_car, vehicle_type="car", timestamp=100.0)
    gid_blue_cam1 = manager.assign("cam_north", 2, crop=blue_car, vehicle_type="car", timestamp=101.0)
    assert gid_red_cam1 != gid_blue_cam1

    # Too early (dt = 2.0s < min_transition_s = 5.0s) -> must NOT link
    gid_too_early = manager.assign("cam_south", 10, crop=red_car, vehicle_type="car", timestamp=102.0)
    assert gid_too_early != gid_red_cam1

    # Valid transition window (dt = 20.0s in [5.0, 60.0]) -> links red car across cameras!
    gid_red_cam2 = manager.assign("cam_south", 11, crop=red_car, vehicle_type="car", timestamp=120.0)
    assert gid_red_cam2 == gid_red_cam1

    # Distinct blue car on cam_south links to blue car, NOT red car
    gid_blue_cam2 = manager.assign("cam_south", 12, crop=blue_car, vehicle_type="car", timestamp=125.0)
    assert gid_blue_cam2 == gid_blue_cam1

    # Expired window (dt = 200.0s > max_transition_s = 60.0s) -> allocates new global_id
    gid_expired = manager.assign("cam_east", 20, crop=red_car, vehicle_type="car", timestamp=350.0)
    assert gid_expired not in {gid_red_cam1, gid_blue_cam1}


def test_reid_confirmed_plate_boost_and_mismatch_protection() -> None:
    manager = CrossCameraReIDManager(
        similarity_threshold=0.75,
        min_transition_s=1.0,
        max_transition_s=100.0,
        plate_boost=0.35,
        plate_mismatch_penalty=0.60,
    )
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_a_shifted = np.array([0.55, 0.835, 0.0, 0.0], dtype=np.float32)  # cos sim = 0.55 < 0.75

    gid_1 = manager.assign(
        "cam_a", 1, embedding=emb_a, confirmed_plate="30A-123.45", timestamp=10.0
    )
    # Matching confirmed plate boosts similarity (0.55 + 0.35 >= 0.75) -> links across cameras
    gid_2 = manager.assign(
        "cam_b", 5, embedding=emb_a_shifted, confirmed_plate="30A12345", timestamp=25.0
    )
    assert gid_2 == gid_1

    # Visually identical twin vehicle with a DIFFERENT confirmed plate must NOT merge!
    gid_twin = manager.assign(
        "cam_c", 9, embedding=emb_a, confirmed_plate="51F-999.99", timestamp=40.0
    )
    assert gid_twin != gid_1


def test_sqlite_global_id_migration_and_api_cross_camera_linking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "legacy_no_gid.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE plate_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT,
                license_plate TEXT,
                confidence REAL,
                bbox_json TEXT,
                plate_bbox_json TEXT,
                source TEXT NOT NULL
            );
            INSERT INTO plate_events(timestamp, camera_id, track_id, license_plate, confidence, source)
            VALUES ('2026-01-01T00:00:00Z', 'cam_legacy', 1, '30A-123.45', 0.91, 'stream');
            """
        )

    store = PlateHistoryStore(db_path)
    legacy_rows = store.query(camera_id="cam_legacy")
    assert len(legacy_rows) == 1
    assert legacy_rows[0]["global_id"] is None

    # Persist new cross-camera linked records and filter by global_id
    store.record_event(
        camera_id="cam_1",
        track_id=1,
        license_plate="51F-888.88",
        confirmed_plate="51F88888",
        confidence=0.95,
        global_id="G-000001",
        source="stream",
    )
    store.record_event(
        camera_id="cam_2",
        track_id=4,
        license_plate="51F-888.88",
        confirmed_plate="51F88888",
        confidence=0.92,
        global_id="G-000001",
        source="stream",
    )
    linked = store.query(global_id="G-000001")
    assert len(linked) == 2
    assert {r["camera_id"] for r in linked} == {"cam_1", "cam_2"}
    assert store.stats()["unique_global_ids"] == 1

    # End-to-end API test: same colored vehicle across two cameras receives identical global_id
    reid = CrossCameraReIDManager(
        extractor=LightweightAppearanceExtractor(),
        similarity_threshold=0.70,
        min_transition_s=0.0,
        max_transition_s=60.0,
        initial_counter=store.max_global_id_counter(),
    )

    def _det(_frame):
        return np.array([[10, 10, 110, 100]], dtype=np.float32), np.array([0.95]), np.array([0])

    def _plate(_crop):
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=int)

    pipeline = OnnxEdgeALPRPipeline.__new__(OnnxEdgeALPRPipeline)
    pipeline.vehicle_detector = _det
    pipeline.plate_detector = _plate
    pipeline.ocr_reader = None
    pipeline.adaptive_preprocess = False
    pipeline.fallback_threshold = None
    pipeline.reid_manager = reid
    pipeline._infer_lock = threading.Lock()

    monkeypatch.delenv("ALPR_API_KEY", raising=False)
    monkeypatch.setenv("ALPR_REID_ENABLED", "true")
    monkeypatch.setattr(api, "get_onnx_pipeline", lambda: pipeline)
    monkeypatch.setattr(api, "_reid_manager", reid)
    monkeypatch.setattr(api, "_history_store", store)
    monkeypatch.setattr(api, "_session_manager", CameraSessionManager(track_id_factory=store.allocate_track_id))
    monkeypatch.setattr(api, "_rate_limiter", api.SlidingWindowRateLimiter())

    frame = np.full((120, 140, 3), (60, 60, 60), dtype=np.uint8)
    frame[10:106, 10:138] = _solid_car_crop((25, 40, 210), (230, 230, 230))
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok

    client = TestClient(api.app)
    r1 = client.post("/predict/frame?camera_id=gate_north", files={"file": ("f1.jpg", encoded.tobytes(), "image/jpeg")})
    r2 = client.post("/predict/frame?camera_id=gate_south", files={"file": ("f2.jpg", encoded.tobytes(), "image/jpeg")})
    assert r1.status_code == 200 and r2.status_code == 200
    gid1 = r1.json()["detections"][0]["global_id"]
    gid2 = r2.json()["detections"][0]["global_id"]
    assert gid1 is not None and gid1 == gid2

    hist = client.get(f"/history?global_id={gid1}").json()
    assert hist["count"] == 2
    assert {e["camera_id"] for e in hist["events"]} == {"gate_north", "gate_south"}
    store.close()


def test_tracking_metrics_perfect_idsw_fp_fn_and_mot_csv(tmp_path: Path) -> None:
    gt = {
        1: [MOTBox(1, 1, 0, 0, 50, 50), MOTBox(1, 2, 200, 0, 250, 50)],
        2: [MOTBox(2, 1, 5, 0, 55, 50), MOTBox(2, 2, 205, 0, 255, 50)],
        3: [MOTBox(3, 1, 10, 0, 60, 50), MOTBox(3, 2, 210, 0, 260, 50)],
        4: [MOTBox(4, 1, 15, 0, 65, 50), MOTBox(4, 2, 215, 0, 265, 50)],
    }

    # Case 1: Perfect tracking
    perfect = evaluate_mot_sequence(gt, gt, iou_threshold=0.5)
    assert perfect["mota"] == 1.0
    assert perfect["idf1"] == 1.0
    assert perfect["id_switches"] == 0
    assert perfect["fp"] == 0 and perfect["fn"] == 0

    # Case 2: Track 1 switches ID from 1 -> 99 at frame 3, plus 1 FP at frame 4 and 1 FN on track 2 at frame 4
    pred = {
        1: [MOTBox(1, 1, 0, 0, 50, 50), MOTBox(1, 2, 200, 0, 250, 50)],
        2: [MOTBox(2, 1, 5, 0, 55, 50), MOTBox(2, 2, 205, 0, 255, 50)],
        3: [MOTBox(3, 99, 10, 0, 60, 50), MOTBox(3, 2, 210, 0, 260, 50)],
        4: [MOTBox(4, 99, 15, 0, 65, 50), MOTBox(4, 77, 400, 400, 450, 450)],
    }
    res = evaluate_mot_sequence(gt, pred, iou_threshold=0.5)
    assert res["id_switches"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    # MOTA = 1 - (FN=1 + FP=1 + IDSW=1) / GT=8 = 5/8 = 0.625
    assert res["mota"] == pytest.approx(0.625, abs=1e-4)
    # Optimal IDTP = 2 (track 1) + 3 (track 2) = 5; IDF1 = 2*5 / (8 + 8) = 0.625
    assert res["idf1"] == pytest.approx(0.625, abs=1e-4)

    # Case 3: MOTChallenge CSV parser + file runner
    gt_file = tmp_path / "gt.txt"
    pred_file = tmp_path / "pred.txt"
    gt_file.write_text("1,1,10,20,50,40,1,-1,-1,-1\n2,1,12,20,50,40,1,-1,-1,-1\n", encoding="utf-8")
    pred_file.write_text("1,5,11,20,50,40,0.95,-1,-1,-1\n2,5,13,20,50,40,0.92,-1,-1,-1\n", encoding="utf-8")
    loaded = load_mot_file(gt_file)
    assert len(loaded) == 2 and loaded[1][0].x2 == 60.0
    file_report = run_mot_file_eval(gt_file, pred_file)
    assert file_report["tracking_overall"]["mota"] == 1.0
    assert file_report["tracking_overall"]["idf1"] == 1.0


def test_cross_camera_metrics_and_builtin_fixture() -> None:
    obs = [(1, "G-1"), (1, "G-1"), (2, "G-2"), (2, "G-3")]
    gid_m = evaluate_cross_camera_global_ids(obs)
    assert gid_m["global_id_f1"] == 0.75
    assert gid_m["global_id_consistency"] == 0.5

    q = [(1, "cam_b", np.array([1.0, 0.0], dtype=np.float32))]
    g = [
        (1, "cam_a", np.array([0.99, 0.1], dtype=np.float32)),
        (2, "cam_a", np.array([0.0, 1.0], dtype=np.float32)),
    ]
    ret = evaluate_reid_retrieval(q, g)
    assert ret["rank1"] == 1.0 and ret["mAP"] == 1.0
    assert cosine_similarity(q[0][2], g[0][2]) > 0.9

    # Built-in reproducible multi-camera fixture
    fixture = run_builtin_fixture(seed=2026)
    assert fixture["tracking_overall"]["mota"] > 0.90
    assert fixture["tracking_overall"]["idf1"] > 0.90
    assert fixture["tracking_overall"]["id_switches"] == 0
    reid_sec = fixture["cross_camera_reid"]
    assert reid_sec["appearance_plus_plate_boost"]["global_id_f1"] > reid_sec["appearance_only"]["global_id_f1"]


def test_tensorrt_probe_reports_status_and_setup_commands() -> None:
    info = _probe_tensorrt()
    assert isinstance(info["runtime_usable"], bool)
    assert "docker_tensorrt_build" in info["setup_commands"]
    assert "docker_tensorrt_benchmark" in info["setup_commands"]

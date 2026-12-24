"""Edge AI inference & multi-stream concurrency benchmark for traffic-alpr-vision ONNX models.

Measures real warm-up + timed inference latency (p50, p95), throughput (FPS),
stage-by-stage E2E breakdown (`preprocess_ms`, `infer_ms`, `postprocess_ms`),
batch-size scaling (`batch=1, 4, 8`) on CUDA FP32/FP16 & TensorRT FP16 (when available),
multi-stream concurrency scaling (1, 2, 4 concurrent camera streams with ByteTrackLite),
peak GPU VRAM (MB), peak CPU RSS (MB), and FP32 box parity IoU.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import resource
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch

from traffic_alpr_vision.detectors.yolo.YOLOv8 import YOLOv8
from traffic_alpr_vision.tracking.bytetrack_lite import ByteTrackLite, _iou_matrix

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = ROOT / "data" / "assets" / "demo.jpg"
DEFAULT_OUT_DIR = ROOT / "benchmarks" / "results"
DEFAULT_TRT_CACHE_DIR = ROOT / "weights" / "trt_cache"

MODELS = [
    ("vehicle_detector", ROOT / "weights" / "vehicle" / "vehicle_detector.onnx", 0.40),
    ("license_plate_detector", ROOT / "weights" / "plate" / "license_plate_detector.onnx", 0.25),
]


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"


def _gpu_memory_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    free_b, total_b = torch.cuda.mem_get_info()
    return round((total_b - free_b) / (1024 * 1024), 1)


def _gpu_driver_version() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        import subprocess

        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        return out.strip().splitlines()[0].strip() if out.strip() else None
    except (OSError, ValueError, RuntimeError):
        return None


def _rss_mb() -> float:
    """Current process RSS (falls back to peak ru_maxrss if /proc unavailable)."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 1)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _preload_pip_tensorrt_libs() -> str | None:
    """If `tensorrt_libs` (from `pip install tensorrt-cu12`) is installed, preload libnvinfer."""
    for base in sys.path:
        cand_dir = Path(base) / "tensorrt_libs"
        if not cand_dir.is_dir():
            continue
        for lib_name in ("libnvinfer.so.10", "libnvinfer.so.8", "libnvinfer.so"):
            lib_path = cand_dir / lib_name
            if lib_path.is_file():
                try:
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                    return str(lib_path)
                except OSError:
                    continue
    return None


def _probe_tensorrt() -> dict[str, Any]:
    """Probe both ONNX Runtime TensorrtExecutionProvider and native Python tensorrt runtime."""
    ort_providers = ort.get_available_providers()
    provider_listed = "TensorrtExecutionProvider" in ort_providers

    preloaded_lib = _preload_pip_tensorrt_libs()
    libnvinfer_loaded: str | None = preloaded_lib
    libnvinfer_err: str | None = None
    if libnvinfer_loaded is None:
        for candidate in ("libnvinfer.so.10", "libnvinfer.so.8", "libnvinfer.so"):
            try:
                ctypes.CDLL(candidate)
                libnvinfer_loaded = candidate
                break
            except OSError as exc:
                libnvinfer_err = str(exc)

    python_trt_version: str | None = None
    try:
        import tensorrt as trt  # type: ignore[import-not-found]

        python_trt_version = str(getattr(trt, "__version__", "installed"))
    except (ImportError, OSError, RuntimeError):
        python_trt_version = None

    ort_trt_usable = bool(provider_listed and libnvinfer_loaded and torch.cuda.is_available())
    native_trt_usable = bool(python_trt_version is not None and torch.cuda.is_available())
    runtime_usable = ort_trt_usable or native_trt_usable

    if ort_trt_usable:
        mode = "ort_tensorrt_ep"
        note = f"TensorRT FP16 active via ORT TensorrtExecutionProvider ({libnvinfer_loaded})"
    elif native_trt_usable:
        mode = "python_tensorrt_engine"
        note = f"TensorRT FP16 active via native Python tensorrt {python_trt_version}"
    elif not torch.cuda.is_available():
        mode = "unavailable_no_cuda"
        note = "CUDA GPU unavailable on host; falling back to CPUExecutionProvider"
    else:
        mode = "unavailable_missing_libnvinfer"
        note = (
            f"TensorrtExecutionProvider listed in ORT {ort.__version__}, "
            f"but TensorRT runtime library is not installed ({libnvinfer_err}); "
            "falling back gracefully to CUDAExecutionProvider FP32/FP16"
        )

    return {
        "provider_listed": provider_listed,
        "ort_tensorrt_usable": ort_trt_usable,
        "native_tensorrt_usable": native_trt_usable,
        "runtime_usable": runtime_usable,
        "active_mode": mode,
        "libnvinfer": libnvinfer_loaded,
        "python_tensorrt_version": python_trt_version,
        "trtexec_available": bool(shutil.which("trtexec")),
        "note": note,
        "setup_commands": {
            "pip_tensorrt_cu12": (
                "pip install tensorrt-cu12 && "
                "export LD_LIBRARY_PATH=$(python -c 'import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))'):$LD_LIBRARY_PATH && "
                "PYTHONPATH=src python benchmarks/benchmark_edge.py"
            ),
            "docker_tensorrt_build": (
                "docker build -f Dockerfile.edge --target edge-tensorrt -t traffic-alpr-edge:trt ."
            ),
            "docker_tensorrt_benchmark": (
                "docker run --rm --gpus all -v $(pwd)/weights:/app/weights "
                "-v $(pwd)/benchmarks:/app/benchmarks traffic-alpr-edge:trt "
                "python benchmarks/benchmark_edge.py"
            ),
            "trtexec_fp16_vehicle": (
                "trtexec --onnx=weights/vehicle/vehicle_detector.onnx "
                "--saveEngine=weights/trt_cache/vehicle_detector_fp16.engine --fp16"
            ),
            "trtexec_fp16_plate": (
                "trtexec --onnx=weights/plate/license_plate_detector.onnx "
                "--saveEngine=weights/trt_cache/license_plate_detector_fp16.engine --fp16"
            ),
        },
    }


def _convert_to_fp16(src_path: Path, dst_path: Path) -> Path:
    import onnx
    from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

    model = onnx.load(str(src_path))
    fp32_aux_inputs: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "Resize":
            for aux_in in node.input[1:]:
                if aux_in:
                    fp32_aux_inputs.add(aux_in)
        elif node.op_type == "Range":
            for aux_in in node.input:
                if aux_in:
                    fp32_aux_inputs.add(aux_in)
    blocked_nodes = [
        node.name
        for node in model.graph.node
        if node.name
        and (
            any(out in fp32_aux_inputs for out in node.output)
            or (node.name.startswith("/model.22/") and node.op_type not in {"Conv", "Sigmoid"})
        )
    ]
    block_list = sorted(
        set(DEFAULT_OP_BLOCK_LIST) | {"Resize", "Upsample", "Range", "NonMaxSuppression", "TopK"}
    )
    fp16_model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=block_list,
        node_block_list=blocked_nodes,
        disable_shape_infer=False,
    )
    onnx.save(fp16_model, str(dst_path))
    return dst_path


def _ort_trt_providers(cache_dir: Path, *, fp16: bool = True) -> list[Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    trt_options = {
        "device_id": 0,
        "trt_fp16_enable": bool(fp16),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir),
        "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,
    }
    return [
        ("TensorrtExecutionProvider", trt_options),
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


class NativeTensorRTDetector:
    """Optional native Python TensorRT FP16 engine builder/runner using PyTorch CUDA tensors."""

    def __init__(
        self,
        onnx_path: Path,
        engine_path: Path,
        *,
        conf_thres: float = 0.4,
        iou_thres: float = 0.5,
        fp16: bool = True,
    ) -> None:
        import tensorrt as trt  # type: ignore[import-not-found]

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine_path = engine_path
        self.engine_path.parent.mkdir(parents=True, exist_ok=True)
        self._post_helper = YOLOv8(
            str(onnx_path),
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            providers=["CPUExecutionProvider"],
        )
        self.input_height = self._post_helper.input_height
        self.input_width = self._post_helper.input_width
        self.engine = self._load_or_build_engine(onnx_path, fp16=fp16)
        self.context = self.engine.create_execution_context()

    def _load_or_build_engine(self, onnx_path: Path, *, fp16: bool) -> Any:
        trt = self.trt
        runtime = trt.Runtime(self.logger)
        if self.engine_path.is_file():
            engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if engine is not None:
                return engine

        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse(onnx_path.read_bytes()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_path.name}: {errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024 * 1024 * 1024)
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        inp = network.get_input(0)
        profile = builder.create_optimization_profile()
        shape = (1, 3, self.input_height, self.input_width)
        profile.set_shape(inp.name, shape, shape, (8, 3, self.input_height, self.input_width))
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"Failed to serialize TensorRT engine for {onnx_path.name}")
        self.engine_path.write_bytes(bytes(serialized))
        return runtime.deserialize_cuda_engine(bytes(serialized))

    def prepare_input(self, image: np.ndarray) -> np.ndarray:
        return self._post_helper.prepare_input(image)

    def inference(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        trt = self.trt
        in_name = self.engine.get_tensor_name(0)
        out_name = self.engine.get_tensor_name(1)
        x_gpu = torch.from_numpy(np.ascontiguousarray(input_tensor)).to("cuda", non_blocking=False)
        self.context.set_input_shape(in_name, tuple(x_gpu.shape))
        out_shape = tuple(self.context.get_tensor_shape(out_name))
        out_dtype = (
            torch.float16
            if self.engine.get_tensor_dtype(out_name) == trt.DataType.HALF
            else torch.float32
        )
        y_gpu = torch.empty(out_shape, dtype=out_dtype, device="cuda")
        self.context.set_tensor_address(in_name, int(x_gpu.data_ptr()))
        self.context.set_tensor_address(out_name, int(y_gpu.data_ptr()))
        stream = torch.cuda.current_stream()
        self.context.execute_async_v3(stream_handle=stream.cuda_stream)
        stream.synchronize()
        return [y_gpu.float().cpu().numpy()]

    def process_output(self, outputs: list[np.ndarray]):
        return self._post_helper.process_output(outputs)


def _benchmark_single(
    model_name: str,
    model_path: Path,
    image: np.ndarray,
    *,
    providers: list[Any],
    precision: str,
    conf_thres: float,
    warmup: int,
    runs: int,
    ref_boxes: np.ndarray | None = None,
    backend_label: str | None = None,
    native_trt_engine_path: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    if native_trt_engine_path is not None:
        detector: Any = NativeTensorRTDetector(
            model_path,
            native_trt_engine_path,
            conf_thres=conf_thres,
            iou_thres=0.5,
            fp16=(precision == "FP16"),
        )
        active_backend = backend_label or "TensorRTNative"
        is_cuda = True
        artifact_size_mb = round(native_trt_engine_path.stat().st_size / (1024 * 1024), 2)
    else:
        detector = YOLOv8(str(model_path), conf_thres=conf_thres, iou_thres=0.5, providers=providers)
        active_providers = detector.session.get_providers()
        active_backend = backend_label or (active_providers[0] if active_providers else "unknown")
        is_cuda = torch.cuda.is_available() and any(
            p in active_providers for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider")
        )
        artifact_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    input_tensor = detector.prepare_input(image)
    for _ in range(warmup):
        detector.inference(input_tensor)
    if is_cuda:
        torch.cuda.synchronize()

    infer_ms: list[float] = []
    peak_vram = _gpu_memory_mb()
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.inference(input_tensor)
        if is_cuda:
            torch.cuda.synchronize()
        infer_ms.append((time.perf_counter() - t0) * 1000.0)
        cur_vram = _gpu_memory_mb()
        if cur_vram is not None and (peak_vram is None or cur_vram > peak_vram):
            peak_vram = cur_vram

    prep_ms: list[float] = []
    post_ms: list[float] = []
    e2e_ms: list[float] = []
    boxes = np.empty((0, 4), dtype=np.float32)
    scores = np.empty((0,), dtype=np.float32)
    for _ in range(max(8, runs // 3)):
        t0 = time.perf_counter()
        tensor = detector.prepare_input(image)
        t1 = time.perf_counter()
        outs = detector.inference(tensor)
        if is_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        boxes, scores, _ = detector.process_output(outs)
        t3 = time.perf_counter()
        prep_ms.append((t1 - t0) * 1000.0)
        post_ms.append((t3 - t2) * 1000.0)
        e2e_ms.append((t3 - t0) * 1000.0)

    boxes_arr = (
        np.asarray(boxes, dtype=np.float32) if len(boxes) > 0 else np.empty((0, 4), dtype=np.float32)
    )
    scores_arr = (
        np.asarray(scores, dtype=np.float32) if len(scores) > 0 else np.empty((0,), dtype=np.float32)
    )

    parity_iou: float | None = None
    if ref_boxes is not None and len(ref_boxes) > 0 and len(boxes_arr) > 0:
        iou = _iou_matrix(ref_boxes, boxes_arr)
        parity_iou = round(float(np.mean(np.max(iou, axis=1))), 4)
    elif ref_boxes is not None and len(ref_boxes) == 0 and len(boxes_arr) == 0:
        parity_iou = 1.0

    p50 = float(np.percentile(infer_ms, 50))
    e2e_p50 = float(np.percentile(e2e_ms, 50))

    record = {
        "model": model_name,
        "backend": active_backend,
        "precision": precision,
        "model_size_mb": artifact_size_mb,
        "input_shape": [1, 3, detector.input_height, detector.input_width],
        "infer_p50_ms": round(p50, 2),
        "infer_p95_ms": round(float(np.percentile(infer_ms, 95)), 2),
        "infer_fps": round(1000.0 / p50, 1) if p50 > 0 else 0.0,
        "preprocess_p50_ms": round(float(np.percentile(prep_ms, 50)), 2),
        "postprocess_p50_ms": round(float(np.percentile(post_ms, 50)), 2),
        "e2e_p50_ms": round(e2e_p50, 2),
        "e2e_fps": round(1000.0 / e2e_p50, 1) if e2e_p50 > 0 else 0.0,
        "detections": len(boxes_arr),
        "top_conf": round(float(np.max(scores_arr)), 4) if len(scores_arr) > 0 else 0.0,
        "fp32_parity_iou": parity_iou,
        "gpu_mem_used_mb": peak_vram,
        "process_rss_mb": _rss_mb(),
    }
    return record, boxes_arr


def _benchmark_batch_scaling(
    model_name: str,
    model_path: Path,
    base_tensor: np.ndarray,
    *,
    precision: str,
    providers: list[Any],
    backend_label: str = "CUDAExecutionProvider",
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup: int = 8,
    runs: int = 30,
) -> list[dict[str, Any]]:
    sess = ort.InferenceSession(str(model_path), providers=providers)
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        batch = np.repeat(base_tensor, bs, axis=0)
        for _ in range(warmup):
            sess.run(out_names, {in_name: batch})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(out_names, {in_name: batch})
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        p50_batch = float(np.percentile(times, 50))
        rows.append(
            {
                "model": model_name,
                "backend": backend_label,
                "precision": precision,
                "batch_size": bs,
                "batch_p50_ms": round(p50_batch, 2),
                "per_frame_ms": round(p50_batch / bs, 2),
                "throughput_fps": round((bs * 1000.0) / p50_batch, 1),
            }
        )
    return rows


def benchmark_multi_stream(
    vehicle_model_path: Path,
    plate_model_path: Path,
    image: np.ndarray,
    *,
    providers: list[Any],
    backend_label: str,
    precision: str,
    stream_counts: tuple[int, ...] = (1, 2, 4),
    frames_per_stream: int = 24,
    warmup_frames: int = 4,
) -> list[dict[str, Any]]:
    """Benchmark 1, 2, and 4 concurrent camera streams end-to-end (vehicle + plate + ByteTrackLite)."""
    veh_det = YOLOv8(str(vehicle_model_path), conf_thres=0.40, iou_thres=0.50, providers=providers)
    plate_det = YOLOv8(str(plate_model_path), conf_thres=0.25, iou_thres=0.50, providers=providers)
    active_backend = veh_det.session.get_providers()[0] if veh_det.session.get_providers() else backend_label
    is_cuda = torch.cuda.is_available() and active_backend in (
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
    )

    # Warm up detectors once
    for _ in range(warmup_frames):
        veh_det(image)
        plate_det(image)
    if is_cuda:
        torch.cuda.synchronize()

    # Pre-generate slightly shifted views per stream so tracker sees realistic frames without disk I/O
    h, w = image.shape[:2]
    rows: list[dict[str, Any]] = []

    def _run_stream_group(n_streams: int) -> dict[str, Any]:
        infer_lock = threading.Lock()
        barrier = threading.Barrier(n_streams)
        stream_latencies: list[list[float]] = [[] for _ in range(n_streams)]
        peak_vram_box: list[float | None] = [_gpu_memory_mb()]
        peak_rss_box: list[float] = [_rss_mb()]
        mem_lock = threading.Lock()

        def _sample_memory() -> None:
            vram = _gpu_memory_mb()
            rss = _rss_mb()
            with mem_lock:
                if vram is not None and (peak_vram_box[0] is None or vram > peak_vram_box[0]):
                    peak_vram_box[0] = vram
                peak_rss_box[0] = max(peak_rss_box[0], rss)

        def _run_stream(stream_idx: int) -> None:
            tracker = ByteTrackLite(track_thresh=0.40, low_thresh=0.15, match_thresh=0.30)
            shift = (stream_idx * 3) % 12
            frame = np.roll(image, shift, axis=1) if shift else image
            barrier.wait()
            for step in range(frames_per_stream):
                t0 = time.perf_counter()
                with infer_lock:
                    v_boxes, v_scores, _ = veh_det(frame)
                    if is_cuda:
                        torch.cuda.synchronize()
                dets = (
                    np.column_stack(
                        [
                            np.asarray(v_boxes, dtype=np.float32),
                            np.asarray(v_scores, dtype=np.float32),
                        ]
                    )
                    if len(v_boxes) > 0
                    else np.empty((0, 5), dtype=np.float32)
                )
                tracked = tracker.update(dets)
                for row in tracked:
                    ix1 = max(0, int(row[0]))
                    iy1 = max(0, int(row[1]))
                    ix2 = min(w, int(row[2]))
                    iy2 = min(h, int(row[3]))
                    crop = frame[iy1:iy2, ix1:ix2]
                    if crop.shape[0] >= 64 and crop.shape[1] >= 64:
                        with infer_lock:
                            plate_det(crop)
                            if is_cuda:
                                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                stream_latencies[stream_idx].append(elapsed_ms)
                if step % 6 == 0:
                    _sample_memory()

        t_wall_0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_streams) as pool:
            futs = [pool.submit(_run_stream, idx) for idx in range(n_streams)]
            for fut in futs:
                fut.result()
        wall_s = max(1e-6, time.perf_counter() - t_wall_0)
        _sample_memory()

        all_latencies = [lat for per_s in stream_latencies for lat in per_s]
        total_frames = len(all_latencies)
        agg_fps = total_frames / wall_s
        return {
            "streams": n_streams,
            "backend": active_backend,
            "precision": precision,
            "frames_per_stream": frames_per_stream,
            "total_frames": total_frames,
            "wall_time_s": round(wall_s, 3),
            "aggregate_fps": round(agg_fps, 1),
            "per_stream_fps": round(agg_fps / n_streams, 1),
            "latency_p50_ms": round(float(np.percentile(all_latencies, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(all_latencies, 95)), 2),
            "peak_gpu_vram_mb": peak_vram_box[0],
            "peak_cpu_rss_mb": round(max(peak_rss_box[0], _peak_rss_mb()), 1),
        }

    for n_streams in stream_counts:
        rows.append(_run_stream_group(n_streams))

    return rows


def run_benchmark(
    image_path: Path = DEFAULT_IMAGE,
    out_dir: Path = DEFAULT_OUT_DIR,
    trt_cache_dir: Path = DEFAULT_TRT_CACHE_DIR,
    cpu_runs: int = 12,
    gpu_runs: int = 40,
    warmup: int = 10,
    multi_stream_frames: int = 24,
) -> dict[str, Any]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read benchmark image: {image_path}")

    trt_info = _probe_tensorrt()
    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers() and torch.cuda.is_available()
    results: list[dict[str, Any]] = []
    batch_scaling: list[dict[str, Any]] = []
    multi_stream: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="alpr_fp16_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        fp16_paths: dict[str, Path] = {}

        for model_name, onnx_path, conf_thres in MODELS:
            if not onnx_path.exists():
                continue

            cpu_rec, cpu_boxes = _benchmark_single(
                model_name,
                onnx_path,
                image,
                providers=["CPUExecutionProvider"],
                precision="FP32",
                conf_thres=conf_thres,
                warmup=max(2, warmup // 3),
                runs=cpu_runs,
                ref_boxes=None,
            )
            results.append(cpu_rec)

            if has_cuda:
                cuda_fp32_rec, fp32_boxes = _benchmark_single(
                    model_name,
                    onnx_path,
                    image,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    precision="FP32",
                    conf_thres=conf_thres,
                    warmup=warmup,
                    runs=gpu_runs,
                    ref_boxes=cpu_boxes,
                )
                results.append(cuda_fp32_rec)

                fp16_path = _convert_to_fp16(onnx_path, tmp_root / f"{model_name}_fp16.onnx")
                fp16_paths[model_name] = fp16_path
                cuda_fp16_rec, _ = _benchmark_single(
                    model_name,
                    fp16_path,
                    image,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    precision="FP16",
                    conf_thres=conf_thres,
                    warmup=warmup,
                    runs=gpu_runs,
                    ref_boxes=fp32_boxes,
                )
                results.append(cuda_fp16_rec)

                # Real TensorRT FP16 run when TensorRT runtime is available
                if trt_info["ort_tensorrt_usable"]:
                    try:
                        trt_providers = _ort_trt_providers(trt_cache_dir / model_name, fp16=True)
                        trt_rec, _ = _benchmark_single(
                            model_name,
                            onnx_path,
                            image,
                            providers=trt_providers,
                            precision="FP16",
                            conf_thres=conf_thres,
                            warmup=warmup,
                            runs=gpu_runs,
                            ref_boxes=fp32_boxes,
                        )
                        results.append(trt_rec)
                    except Exception as exc:  # noqa: BLE001
                        trt_info["runtime_error"] = f"ORT TensorRT EP failed for {model_name}: {exc}"
                elif trt_info["native_tensorrt_usable"]:
                    try:
                        engine_path = trt_cache_dir / f"{model_name}_fp16.engine"
                        trt_rec, _ = _benchmark_single(
                            model_name,
                            onnx_path,
                            image,
                            providers=[],
                            precision="FP16",
                            conf_thres=conf_thres,
                            warmup=warmup,
                            runs=gpu_runs,
                            ref_boxes=fp32_boxes,
                            backend_label="TensorRTNative",
                            native_trt_engine_path=engine_path,
                        )
                        results.append(trt_rec)
                    except Exception as exc:  # noqa: BLE001
                        trt_info["runtime_error"] = f"Native TensorRT failed for {model_name}: {exc}"

                # Multi-camera batching sweep (batch=1, 4, 8) comparing FP32 vs FP16
                det_tmp = YOLOv8(str(onnx_path), providers=["CPUExecutionProvider"])
                base_tensor = det_tmp.prepare_input(image)
                batch_scaling.extend(
                    _benchmark_batch_scaling(
                        model_name,
                        onnx_path,
                        base_tensor,
                        precision="FP32",
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                )
                batch_scaling.extend(
                    _benchmark_batch_scaling(
                        model_name,
                        fp16_path,
                        base_tensor,
                        precision="FP16",
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                )
                if trt_info["ort_tensorrt_usable"]:
                    try:
                        batch_scaling.extend(
                            _benchmark_batch_scaling(
                                model_name,
                                onnx_path,
                                base_tensor,
                                precision="FP16",
                                providers=_ort_trt_providers(
                                    trt_cache_dir / f"{model_name}_batch", fp16=True
                                ),
                                backend_label="TensorrtExecutionProvider",
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        trt_info["batch_runtime_error"] = str(exc)

        # Multi-stream concurrency benchmark (1, 2, 4 concurrent streams end-to-end)
        veh_onnx = MODELS[0][1]
        plate_onnx = MODELS[1][1]
        if veh_onnx.exists() and plate_onnx.exists():
            if has_cuda and "vehicle_detector" in fp16_paths and "license_plate_detector" in fp16_paths:
                multi_stream.extend(
                    benchmark_multi_stream(
                        fp16_paths["vehicle_detector"],
                        fp16_paths["license_plate_detector"],
                        image,
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                        backend_label="CUDAExecutionProvider",
                        precision="FP16",
                        stream_counts=(1, 2, 4),
                        frames_per_stream=multi_stream_frames,
                    )
                )
                if trt_info["ort_tensorrt_usable"]:
                    try:
                        multi_stream.extend(
                            benchmark_multi_stream(
                                veh_onnx,
                                plate_onnx,
                                image,
                                providers=_ort_trt_providers(trt_cache_dir / "multistream", fp16=True),
                                backend_label="TensorrtExecutionProvider",
                                precision="FP16",
                                stream_counts=(1, 2, 4),
                                frames_per_stream=multi_stream_frames,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        trt_info["multistream_runtime_error"] = str(exc)
            else:
                multi_stream.extend(
                    benchmark_multi_stream(
                        veh_onnx,
                        plate_onnx,
                        image,
                        providers=["CPUExecutionProvider"],
                        backend_label="CPUExecutionProvider",
                        precision="FP32",
                        stream_counts=(1, 2, 4),
                        frames_per_stream=max(6, multi_stream_frames // 3),
                    )
                )

    if len({row["model"] for row in results}) != len(MODELS):
        raise FileNotFoundError("Both production ONNX models are required for the benchmark")

    cudnn_ver = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu": _gpu_name(),
            "gpu_driver": _gpu_driver_version(),
            "cuda_available": has_cuda,
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": cudnn_ver,
            "cpu_count": os.cpu_count(),
            "cpu": (
                next(
                    (
                        line.split(":", 1)[1].strip()
                        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
                        if line.startswith("model name")
                    ),
                    platform.processor(),
                )
                if Path("/proc/cpuinfo").exists()
                else platform.processor()
            ),
            "logical_cpus_in_affinity": (
                len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            ),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "onnxruntime_providers": ort.get_available_providers(),
            "torch_version": torch.__version__,
            "tensorrt_version": trt_info["python_tensorrt_version"],
        },
        "benchmark_image": {
            "path": str(image_path.relative_to(ROOT)) if image_path.is_relative_to(ROOT) else str(image_path),
            "resolution": f"{image.shape[1]}x{image.shape[0]}",
        },
        "tensorrt": trt_info,
        "results": results,
        "batch_scaling": batch_scaling,
        "multi_stream": multi_stream,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "edge_benchmark.md").write_text(_format_markdown(report), encoding="utf-8")
    return report


def _format_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    trt = report["tensorrt"]
    lines = [
        "# Edge AI Inference & Multi-Stream Benchmark (`traffic-alpr-vision`)",
        "",
        f"- **GPU:** `{hw['gpu']}` (Driver `{hw.get('gpu_driver') or 'n/a'}`, CUDA `{hw.get('cuda_runtime_version') or 'n/a'}`, cuDNN `{hw.get('cudnn_version') or 'n/a'}`)",
        f"- **CPU:** `{hw['cpu']}` ({hw['logical_cpus_in_affinity']} logical CPUs in affinity)",
        f"- **Run timestamp:** `{report['timestamp_utc']}`",
        f"- **Runtime:** `python {hw.get('python_version', 'n/a')}` | `onnxruntime {hw['onnxruntime_version']}` | `torch {hw['torch_version']}` | `tensorrt {hw.get('tensorrt_version') or 'not installed'}`",
        f"- **Test Image:** `{report['benchmark_image']['path']}` (`{report['benchmark_image']['resolution']}` -> `640x640`)",
        "",
        "## 1. Single-Stream Batch=1 Latency Breakdown (Preprocess vs Infer vs Postprocess)",
        "",
        "| Model | Backend | Prec | Size (MB) | Prep (ms) | Infer p50 (ms) | Infer p95 (ms) | Post (ms) | E2E p50 (ms) | Infer FPS | Parity IoU |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        parity = f"{r['fp32_parity_iou']:.4f}" if r["fp32_parity_iou"] is not None else "baseline"
        lines.append(
            f"| `{r['model']}` | `{r['backend']}` | {r['precision']} | {r['model_size_mb']:.2f} "
            f"| {r['preprocess_p50_ms']:.2f} | {r['infer_p50_ms']:.2f} | {r['infer_p95_ms']:.2f} | {r['postprocess_p50_ms']:.2f} "
            f"| {r['e2e_p50_ms']:.2f} | {r['infer_fps']:.1f} | {parity} |"
        )

    if report.get("multi_stream"):
        lines.extend(
            [
                "",
                "## 2. Multi-Stream Concurrency Scaling (Vehicle + Plate ONNX + ByteTrackLite)",
                "",
                "| Streams | Backend | Prec | Aggregate FPS | Per-Stream FPS | Latency p50 (ms) | Latency p95 (ms) | Peak GPU VRAM (MB) | Peak CPU RSS (MB) |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in report["multi_stream"]:
            vram_s = f"{m['peak_gpu_vram_mb']:.1f}" if m["peak_gpu_vram_mb"] is not None else "n/a"
            lines.append(
                f"| {m['streams']} | `{m['backend']}` | {m['precision']} | **{m['aggregate_fps']:.1f}** "
                f"| {m['per_stream_fps']:.1f} | {m['latency_p50_ms']:.2f} | {m['latency_p95_ms']:.2f} "
                f"| {vram_s} | {m['peak_cpu_rss_mb']:.1f} |"
            )

    if report["batch_scaling"]:
        lines.extend(
            [
                "",
                "## 3. Multi-Camera Batch Scaling on GPU (FP32 vs FP16 Tensor Cores)",
                "",
                "| Model | Backend | Precision | Batch Size | Batch p50 (ms) | Per-Frame (ms) | Throughput (FPS) |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for b in report["batch_scaling"]:
            lines.append(
                f"| `{b['model']}` | `{b.get('backend', 'CUDAExecutionProvider')}` | {b['precision']} | {b['batch_size']} "
                f"| {b['batch_p50_ms']:.2f} | {b['per_frame_ms']:.2f} | **{b['throughput_fps']:.1f}** |"
            )

    setup = trt.get("setup_commands", {})
    lines.extend(
        [
            "",
            "## 4. TensorRT FP16 Runtime Status & Reproducible Deployment Commands",
            f"- **TensorRT status on this host:** `{trt['active_mode']}` — {trt['note']}",
            f"- **Install TensorRT in local CUDA 12 env:** `{setup.get('pip_tensorrt_cu12', '')}`",
            f"- **Build TensorRT Edge Docker image:** `{setup.get('docker_tensorrt_build', '')}`",
            f"- **Run TensorRT benchmark in Docker:** `{setup.get('docker_tensorrt_benchmark', '')}`",
            f"- **Build Vehicle FP16 Engine (`trtexec`):** `{setup.get('trtexec_fp16_vehicle', '')}`",
            f"- **Build Plate FP16 Engine (`trtexec`):** `{setup.get('trtexec_fp16_plate', '')}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ONNX CPU/CUDA/TensorRT FP32/FP16 & multi-stream Edge AI benchmark."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--trt-cache-dir", type=Path, default=DEFAULT_TRT_CACHE_DIR)
    parser.add_argument("--cpu-runs", type=int, default=12)
    parser.add_argument("--gpu-runs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--multi-stream-frames", type=int, default=24)
    args = parser.parse_args()

    report = run_benchmark(
        image_path=args.image,
        out_dir=args.out_dir,
        trt_cache_dir=args.trt_cache_dir,
        cpu_runs=args.cpu_runs,
        gpu_runs=args.gpu_runs,
        warmup=args.warmup,
        multi_stream_frames=args.multi_stream_frames,
    )
    print(_format_markdown(report))


if __name__ == "__main__":
    main()

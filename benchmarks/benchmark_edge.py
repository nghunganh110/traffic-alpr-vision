"""Edge AI inference benchmark for traffic-alpr-vision ONNX models.

Measures real warm-up + timed inference latency (p50, mean, p95), throughput (FPS),
stage-by-stage E2E breakdown (`preprocess_ms`, `infer_ms`, `postprocess_ms`),
batch-size scaling (`batch=1, 4, 8`) on CUDA FP32 vs FP16, and FP32 box parity IoU.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import resource
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

from traffic_alpr_vision.detectors.yolo.YOLOv8 import YOLOv8
from traffic_alpr_vision.tracking.bytetrack_lite import _iou_matrix

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = ROOT / "data" / "assets" / "demo.jpg"
DEFAULT_OUT_DIR = ROOT / "benchmarks" / "results"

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


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _convert_to_fp16(src_path: Path, dst_path: Path) -> Path:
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
    block_list = sorted(set(DEFAULT_OP_BLOCK_LIST) | {"Resize", "Upsample", "Range", "NonMaxSuppression", "TopK"})
    fp16_model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=block_list,
        node_block_list=blocked_nodes,
        disable_shape_infer=False,
    )
    onnx.save(fp16_model, str(dst_path))
    return dst_path


def _probe_tensorrt() -> dict[str, Any]:
    available = "TensorrtExecutionProvider" in ort.get_available_providers()
    usable = False
    reason = "Provider not compiled in onnxruntime"
    if available:
        try:
            ctypes.CDLL("libnvinfer.so.10")
            usable = True
            reason = "TensorRT runtime available"
        except OSError as exc:
            reason = f"TensorrtExecutionProvider listed but libnvinfer not installed ({exc})"
    return {
        "provider_listed": available,
        "runtime_usable": usable,
        "note": reason,
        "trtexec_fp16_cmd": (
            "trtexec --onnx=weights/vehicle/vehicle_detector.onnx "
            "--saveEngine=weights/vehicle/vehicle_detector_fp16.engine --fp16"
        ),
        "trtexec_int8_cmd": (
            "trtexec --onnx=weights/vehicle/vehicle_detector.onnx "
            "--saveEngine=weights/vehicle/vehicle_detector_int8.engine --int8 --fp16"
        ),
    }


def _benchmark_single(
    model_name: str,
    model_path: Path,
    image: np.ndarray,
    *,
    providers: list[str],
    precision: str,
    conf_thres: float,
    warmup: int,
    runs: int,
    ref_boxes: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    detector = YOLOv8(str(model_path), conf_thres=conf_thres, iou_thres=0.5, providers=providers)
    active_providers = detector.session.get_providers()
    is_cuda = torch.cuda.is_available() and "CUDAExecutionProvider" in active_providers

    input_tensor = detector.prepare_input(image)
    for _ in range(warmup):
        detector.inference(input_tensor)
    if is_cuda:
        torch.cuda.synchronize()

    infer_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.inference(input_tensor)
        if is_cuda:
            torch.cuda.synchronize()
        infer_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure stage-by-stage E2E breakdown (CPU cv2 preprocess vs ORT infer vs NumPy NMS postprocess)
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

    boxes_arr = np.asarray(boxes, dtype=np.float32) if len(boxes) > 0 else np.empty((0, 4), dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32) if len(scores) > 0 else np.empty((0,), dtype=np.float32)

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
        "backend": active_providers[0] if active_providers else "unknown",
        "precision": precision,
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "input_shape": [1, 3, detector.input_height, detector.input_width],
        "infer_p50_ms": round(p50, 2),
        "infer_p95_ms": round(float(np.percentile(infer_ms, 95)), 2),
        "infer_fps": round(1000.0 / p50, 1) if p50 > 0 else 0.0,
        "preprocess_p50_ms": round(float(np.percentile(prep_ms, 50)), 2),
        "postprocess_p50_ms": round(float(np.percentile(post_ms, 50)), 2),
        "e2e_p50_ms": round(e2e_p50, 2),
        "e2e_fps": round(1000.0 / e2e_p50, 1) if e2e_p50 > 0 else 0.0,
        "detections": int(len(boxes_arr)),
        "top_conf": round(float(np.max(scores_arr)), 4) if len(scores_arr) > 0 else 0.0,
        "fp32_parity_iou": parity_iou,
        "gpu_mem_used_mb": _gpu_memory_mb(),
        "process_rss_mb": _rss_mb(),
    }
    return record, boxes_arr


def _benchmark_batch_scaling(
    model_name: str,
    model_path: Path,
    base_tensor: np.ndarray,
    *,
    precision: str,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup: int = 8,
    runs: int = 30,
) -> list[dict[str, Any]]:
    sess = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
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
                "precision": precision,
                "batch_size": bs,
                "batch_p50_ms": round(p50_batch, 2),
                "per_frame_ms": round(p50_batch / bs, 2),
                "throughput_fps": round((bs * 1000.0) / p50_batch, 1),
            }
        )
    return rows


def run_benchmark(
    image_path: Path = DEFAULT_IMAGE,
    out_dir: Path = DEFAULT_OUT_DIR,
    cpu_runs: int = 12,
    gpu_runs: int = 40,
    warmup: int = 10,
) -> dict[str, Any]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read benchmark image: {image_path}")

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers() and torch.cuda.is_available()
    results: list[dict[str, Any]] = []
    batch_scaling: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="alpr_fp16_") as tmp_dir:
        tmp_root = Path(tmp_dir)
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

                # Multi-camera batching sweep (batch=1, 4, 8) comparing FP32 vs FP16 Tensor Core utilization
                det_tmp = YOLOv8(str(onnx_path), providers=["CPUExecutionProvider"])
                base_tensor = det_tmp.prepare_input(image)
                batch_scaling.extend(
                    _benchmark_batch_scaling(model_name, onnx_path, base_tensor, precision="FP32")
                )
                batch_scaling.extend(
                    _benchmark_batch_scaling(model_name, fp16_path, base_tensor, precision="FP16")
                )

    if len({row["model"] for row in results}) != len(MODELS):
        raise FileNotFoundError("Both production ONNX models are required for the benchmark")
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu": _gpu_name(),
            "cuda_available": has_cuda,
            "cpu_count": os.cpu_count(),
            "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists()
                   else platform.processor(),
            "logical_cpus_in_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "platform": platform.platform(),
            "onnxruntime_version": ort.__version__,
            "torch_version": torch.__version__,
        },
        "benchmark_image": {
            "path": str(image_path.relative_to(ROOT)) if image_path.is_relative_to(ROOT) else str(image_path),
            "resolution": f"{image.shape[1]}x{image.shape[0]}",
        },
        "tensorrt": _probe_tensorrt(),
        "results": results,
        "batch_scaling": batch_scaling,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "edge_benchmark.md").write_text(_format_markdown(report), encoding="utf-8")
    return report


def _format_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    lines = [
        "# Edge AI Inference Benchmark (`traffic-alpr-vision`)",
        "",
        f"- **GPU** `{hw['gpu']}` | **CPU** `{hw['cpu']}` ({hw['logical_cpus_in_affinity']} logical CPUs in affinity)",
        f"- **Run timestamp** `{report['timestamp_utc']}`",
        f"- **Runtime:** `onnxruntime {hw['onnxruntime_version']}` | `torch {hw['torch_version']}`",
        f"- **Test Image:** `{report['benchmark_image']['path']}` (`{report['benchmark_image']['resolution']}` -> `640x640`)",
        "",
        "## 1. Batch=1 Latency Breakdown (Preprocess vs Infer vs Postprocess)",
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

    if report["batch_scaling"]:
        lines.extend(
            [
                "",
                "## 2. Multi-Camera Batch Scaling on CUDA (FP32 vs FP16 Tensor Cores)",
                "",
                "| Model | Precision | Batch Size | Batch p50 (ms) | Per-Frame (ms) | Throughput (FPS) |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for b in report["batch_scaling"]:
            lines.append(
                f"| `{b['model']}` | {b['precision']} | {b['batch_size']} "
                f"| {b['batch_p50_ms']:.2f} | {b['per_frame_ms']:.2f} | **{b['throughput_fps']:.1f}** |"
            )

    trt = report["tensorrt"]
    lines.extend(
        [
            "",
            "## 3. Notes on FP16 Overhead & TensorRT Deployment",
            f"- **TensorRT status on this host:** `{trt['note']}`",
            f"- **FP16 Engine Build:** `{trt['trtexec_fp16_cmd']}`",
            f"- **INT8 Engine Build:** `{trt['trtexec_int8_cmd']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ONNX CPU/CUDA FP32/FP16 Edge AI benchmark.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cpu-runs", type=int, default=12)
    parser.add_argument("--gpu-runs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    report = run_benchmark(
        image_path=args.image,
        out_dir=args.out_dir,
        cpu_runs=args.cpu_runs,
        gpu_runs=args.gpu_runs,
        warmup=args.warmup,
    )
    print(_format_markdown(report))


if __name__ == "__main__":
    main()

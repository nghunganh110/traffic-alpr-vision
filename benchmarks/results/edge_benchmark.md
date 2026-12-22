# Edge AI Inference Benchmark (`traffic-alpr-vision`)

- **GPU** `NVIDIA GeForce RTX 4060 Laptop GPU` | **CPU** `13th Gen Intel(R) Core(TM) i9-13900HX` (32 logical CPUs in affinity)
- **Run timestamp** `2026-12-22T13:52:26.505537+00:00`
- **Runtime:** `onnxruntime 1.24.4` | `torch 2.6.0+cu124`
- **Test Image:** `data/assets/demo.jpg` (`1639x925` -> `640x640`)

## 1. Batch=1 Latency Breakdown (Preprocess vs Infer vs Postprocess)

| Model | Backend | Prec | Size (MB) | Prep (ms) | Infer p50 (ms) | Infer p95 (ms) | Post (ms) | E2E p50 (ms) | Infer FPS | Parity IoU |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vehicle_detector` | `CPUExecutionProvider` | FP32 | 27.66 | 4.24 | 65.62 | 67.14 | 0.35 | 70.10 | 15.2 | baseline |
| `vehicle_detector` | `CUDAExecutionProvider` | FP32 | 27.66 | 2.47 | 8.39 | 9.35 | 0.26 | 11.13 | 119.2 | 0.9997 |
| `vehicle_detector` | `CUDAExecutionProvider` | FP16 | 14.02 | 2.32 | 7.23 | 7.38 | 0.22 | 10.05 | 138.4 | 0.9973 |
| `license_plate_detector` | `CPUExecutionProvider` | FP32 | 11.53 | 4.32 | 25.70 | 26.03 | 0.37 | 32.03 | 38.9 | baseline |
| `license_plate_detector` | `CUDAExecutionProvider` | FP32 | 11.53 | 3.15 | 3.85 | 3.97 | 0.31 | 7.48 | 259.8 | 0.9997 |
| `license_plate_detector` | `CUDAExecutionProvider` | FP16 | 5.87 | 2.20 | 4.11 | 4.27 | 0.20 | 6.42 | 243.1 | 0.9863 |

## 2. Multi-Camera Batch Scaling on CUDA (FP32 vs FP16 Tensor Cores)

| Model | Precision | Batch Size | Batch p50 (ms) | Per-Frame (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|---:|
| `vehicle_detector` | FP32 | 1 | 7.51 | 7.51 | **133.1** |
| `vehicle_detector` | FP32 | 4 | 22.36 | 5.59 | **178.9** |
| `vehicle_detector` | FP32 | 8 | 46.48 | 5.81 | **172.1** |
| `vehicle_detector` | FP16 | 1 | 6.83 | 6.83 | **146.3** |
| `vehicle_detector` | FP16 | 4 | 17.63 | 4.41 | **226.9** |
| `vehicle_detector` | FP16 | 8 | 34.83 | 4.35 | **229.7** |
| `license_plate_detector` | FP32 | 1 | 3.16 | 3.16 | **316.0** |
| `license_plate_detector` | FP32 | 4 | 9.05 | 2.26 | **441.9** |
| `license_plate_detector` | FP32 | 8 | 18.97 | 2.37 | **421.8** |
| `license_plate_detector` | FP16 | 1 | 3.78 | 3.78 | **264.3** |
| `license_plate_detector` | FP16 | 4 | 8.07 | 2.02 | **496.0** |
| `license_plate_detector` | FP16 | 8 | 15.99 | 2.00 | **500.2** |

## 3. Notes on FP16 Overhead & TensorRT Deployment
- **TensorRT status on this host:** `TensorrtExecutionProvider listed but libnvinfer not installed (libnvinfer.so.10: cannot open shared object file: No such file or directory)`
- **FP16 Engine Build:** `trtexec --onnx=weights/vehicle/vehicle_detector.onnx --saveEngine=weights/vehicle/vehicle_detector_fp16.engine --fp16`
- **INT8 Engine Build:** `trtexec --onnx=weights/vehicle/vehicle_detector.onnx --saveEngine=weights/vehicle/vehicle_detector_int8.engine --int8 --fp16`

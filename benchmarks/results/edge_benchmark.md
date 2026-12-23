# Edge AI Inference & Multi-Stream Benchmark (`traffic-alpr-vision`)

- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (Driver `570.195.03`, CUDA `12.4`, cuDNN `90100`)
- **CPU:** `13th Gen Intel(R) Core(TM) i9-13900HX` (32 logical CPUs in affinity)
- **Run timestamp:** `2026-12-23T05:28:43.778186+00:00`
- **Runtime:** `python 3.13.12` | `onnxruntime 1.24.4` | `torch 2.6.0+cu124` | `tensorrt 10.16.1.11`
- **Test Image:** `data/assets/demo.jpg` (`1639x925` -> `640x640`)

## 1. Single-Stream Batch=1 Latency Breakdown (Preprocess vs Infer vs Postprocess)

| Model | Backend | Prec | Size (MB) | Prep (ms) | Infer p50 (ms) | Infer p95 (ms) | Post (ms) | E2E p50 (ms) | Infer FPS | Parity IoU |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vehicle_detector` | `CPUExecutionProvider` | FP32 | 27.66 | 3.43 | 64.58 | 65.94 | 0.32 | 69.14 | 15.5 | baseline |
| `vehicle_detector` | `CUDAExecutionProvider` | FP32 | 27.66 | 2.08 | 7.94 | 8.69 | 0.23 | 10.42 | 125.9 | 0.9997 |
| `vehicle_detector` | `CUDAExecutionProvider` | FP16 | 14.02 | 2.10 | 7.26 | 7.40 | 0.22 | 9.73 | 137.8 | 0.9973 |
| `vehicle_detector` | `TensorrtExecutionProvider` | FP16 | 27.66 | 2.07 | 3.05 | 3.14 | 0.24 | 5.56 | 327.9 | 0.9995 |
| `license_plate_detector` | `CPUExecutionProvider` | FP32 | 11.53 | 3.26 | 26.25 | 26.79 | 0.44 | 29.87 | 38.1 | baseline |
| `license_plate_detector` | `CUDAExecutionProvider` | FP32 | 11.53 | 2.88 | 3.89 | 4.06 | 0.35 | 7.33 | 257.0 | 0.9997 |
| `license_plate_detector` | `CUDAExecutionProvider` | FP16 | 5.87 | 2.31 | 4.60 | 4.81 | 0.23 | 6.56 | 217.6 | 0.9863 |
| `license_plate_detector` | `TensorrtExecutionProvider` | FP16 | 11.53 | 1.97 | 1.84 | 1.88 | 0.19 | 4.19 | 544.8 | 0.9979 |

## 2. Multi-Stream Concurrency Scaling (Vehicle + Plate ONNX + ByteTrackLite)

| Streams | Backend | Prec | Aggregate FPS | Per-Stream FPS | Latency p50 (ms) | Latency p95 (ms) | Peak GPU VRAM (MB) | Peak CPU RSS (MB) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `CUDAExecutionProvider` | FP16 | **38.8** | 38.8 | 21.72 | 52.97 | 345.9 | 3171.1 |
| 2 | `CUDAExecutionProvider` | FP16 | **37.3** | 18.6 | 46.72 | 72.42 | 345.9 | 3171.1 |
| 4 | `CUDAExecutionProvider` | FP16 | **33.5** | 8.4 | 116.32 | 156.56 | 345.9 | 3171.1 |
| 1 | `TensorrtExecutionProvider` | FP16 | **74.9** | 74.9 | 13.14 | 14.75 | 333.9 | 3171.1 |
| 2 | `TensorrtExecutionProvider` | FP16 | **55.6** | 27.8 | 32.12 | 50.86 | 333.9 | 3171.1 |
| 4 | `TensorrtExecutionProvider` | FP16 | **43.2** | 10.8 | 83.96 | 125.09 | 333.9 | 3171.1 |

## 3. Multi-Camera Batch Scaling on GPU (FP32 vs FP16 Tensor Cores)

| Model | Backend | Precision | Batch Size | Batch p50 (ms) | Per-Frame (ms) | Throughput (FPS) |
|---|---|---|---:|---:|---:|---:|
| `vehicle_detector` | `CUDAExecutionProvider` | FP32 | 1 | 7.54 | 7.54 | **132.6** |
| `vehicle_detector` | `CUDAExecutionProvider` | FP32 | 4 | 22.38 | 5.60 | **178.7** |
| `vehicle_detector` | `CUDAExecutionProvider` | FP32 | 8 | 46.62 | 5.83 | **171.6** |
| `vehicle_detector` | `CUDAExecutionProvider` | FP16 | 1 | 6.77 | 6.77 | **147.7** |
| `vehicle_detector` | `CUDAExecutionProvider` | FP16 | 4 | 17.62 | 4.41 | **227.0** |
| `vehicle_detector` | `CUDAExecutionProvider` | FP16 | 8 | 35.05 | 4.38 | **228.3** |
| `vehicle_detector` | `TensorrtExecutionProvider` | FP16 | 1 | 2.60 | 2.60 | **384.4** |
| `vehicle_detector` | `TensorrtExecutionProvider` | FP16 | 4 | 7.88 | 1.97 | **507.5** |
| `vehicle_detector` | `TensorrtExecutionProvider` | FP16 | 8 | 15.50 | 1.94 | **516.0** |
| `license_plate_detector` | `CUDAExecutionProvider` | FP32 | 1 | 3.41 | 3.41 | **293.5** |
| `license_plate_detector` | `CUDAExecutionProvider` | FP32 | 4 | 9.02 | 2.25 | **443.5** |
| `license_plate_detector` | `CUDAExecutionProvider` | FP32 | 8 | 18.93 | 2.37 | **422.6** |
| `license_plate_detector` | `CUDAExecutionProvider` | FP16 | 1 | 4.06 | 4.06 | **246.6** |
| `license_plate_detector` | `CUDAExecutionProvider` | FP16 | 4 | 8.08 | 2.02 | **495.0** |
| `license_plate_detector` | `CUDAExecutionProvider` | FP16 | 8 | 16.18 | 2.02 | **494.5** |
| `license_plate_detector` | `TensorrtExecutionProvider` | FP16 | 1 | 1.43 | 1.43 | **698.4** |
| `license_plate_detector` | `TensorrtExecutionProvider` | FP16 | 4 | 4.30 | 1.07 | **930.3** |
| `license_plate_detector` | `TensorrtExecutionProvider` | FP16 | 8 | 8.25 | 1.03 | **969.3** |

## 4. TensorRT FP16 Runtime Status & Reproducible Deployment Commands
- **TensorRT status on this host:** `ort_tensorrt_ep` — TensorRT FP16 active via ORT TensorrtExecutionProvider (/home/hunganh/miniconda3/envs/test_env/lib/python3.13/site-packages/tensorrt_libs/libnvinfer.so.10)
- **Install TensorRT in local CUDA 12 env:** `pip install tensorrt-cu12 && export LD_LIBRARY_PATH=$(python -c 'import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))'):$LD_LIBRARY_PATH && PYTHONPATH=src python benchmarks/benchmark_edge.py`
- **Build TensorRT Edge Docker image:** `docker build -f Dockerfile.edge --target edge-tensorrt -t traffic-alpr-edge:trt .`
- **Run TensorRT benchmark in Docker:** `docker run --rm --gpus all -v $(pwd)/weights:/app/weights -v $(pwd)/benchmarks:/app/benchmarks traffic-alpr-edge:trt python benchmarks/benchmark_edge.py`
- **Build Vehicle FP16 Engine (`trtexec`):** `trtexec --onnx=weights/vehicle/vehicle_detector.onnx --saveEngine=weights/trt_cache/vehicle_detector_fp16.engine --fp16`
- **Build Plate FP16 Engine (`trtexec`):** `trtexec --onnx=weights/plate/license_plate_detector.onnx --saveEngine=weights/trt_cache/license_plate_detector_fp16.engine --fp16`

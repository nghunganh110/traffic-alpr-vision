# traffic-alpr-vision

Edge AI traffic monitoring with ONNX Runtime / TensorRT-ready vehicle and plate
detection, per-camera ByteTrack-Lite tracking, lightweight cross-camera ReID
(`global_id`), and confidence-weighted Vietnamese plate OCR.

```mermaid
flowchart LR
    rtsp[RTSP / Multi-Camera Streams] --> buffer[Bounded latest-frame buffer]
    http[POST /predict/frame] --> tracker
    buffer --> tracker[Per-camera ByteTrack-Lite + ONNX/TRT Detection]
    tracker --> ocr[Tesseract + sliding OCR consensus]
    tracker --> reid[Cross-Camera ReID Manager\nAppearance + Spatio-Temporal + Plate Boost]
    ocr --> reid
    reid -->|global_id| db[(SQLite track & global_id history)]
    ocr -->|Repeated low-confidence OCR| vlm[Ollama / Gemini VLM worker]
    vlm --> db
    db -->|New tracks| twin[Digital Twin webhook worker]
    db --> ui[History & camera WebApp]
    tracker --> prometheus[Prometheus metrics]
```

## Quickstart

```bash
docker compose up --build
```

The Compose stack runs the ALPR API on port `7862` and WebApp on port `7863`.
For a CPU host with Python dependencies and Tesseract installed:

```bash
ALPR_DEVICE=cpu PYTHONPATH=src uvicorn traffic_alpr_vision.api.app:app --port 7862
```

For an NVIDIA TensorRT FP16 GPU edge container (`Dockerfile.edge` `edge-tensorrt` target):

```bash
docker build -f Dockerfile.edge --target edge-tensorrt -t traffic-alpr-edge:trt .
docker run --rm --gpus all -p 7862:7862 -v $(pwd)/weights:/app/weights traffic-alpr-edge:trt
```

### API Usage (Multi-Camera Tracking + Cross-Camera `global_id`)

```bash
curl -F file=@data/assets/demo.jpg 'http://localhost:7862/predict/frame?camera_id=cam_north'
curl -F file=@data/assets/demo.jpg 'http://localhost:7862/predict/frame?camera_id=cam_south'
curl 'http://localhost:7862/history?camera_id=cam_north'
curl 'http://localhost:7862/history?global_id=G-000001'
```

- **Per-Camera Tracking & Plate Consensus:** Use the same `camera_id` for consecutive frames. Responses include `track_id`, `global_id`, `license_plate`, `confirmed_plate`, `vote_count`, and `stability_score` over a 7-frame confidence-weighted window.
- **Cross-Camera ReID (`global_id`):** Enabled by default (`ALPR_REID_ENABLED=true`). Links tracks across distinct `camera_id` streams using L2-normalized appearance cosine similarity + configurable spatio-temporal transition window (`ALPR_REID_MIN_TRANSITION_S`, `ALPR_REID_MAX_TRANSITION_S`) + confirmed-plate consistency boost (`ALPR_REID_PLATE_BOOST`) and mismatch protection. Defaults to zero-weight `LightweightAppearanceExtractor` (spatial HSV/LAB + gradient HOG), or set `ALPR_REID_MODEL=/path/to/osnet.onnx` to plug in an ONNX/PyTorch ReID backbone.
- **SQLite Persistence:** Assigns durable per-camera `track_id`s, persists `global_id` (with automatic backward-compatible migration for existing SQLite databases), and supports filtering `/history` by `camera_id`, `plate`, or `global_id`.

### Configuration & Security

Export values from [.env.example](.env.example) through your deployment environment:
- `ALPR_API_KEY`: requires `X-API-Key` header on inference, `/history`, `/cameras`, `/reset`, and `/metrics`.
- `ALPR_STREAM_SOURCES`: JSON object mapping `camera_id` to RTSP URLs or video paths.
- `CAMERA_DISTRICT_MAP` & `TWIN_INGEST_URL`: publishes `traffic_flow` telemetry webhooks for new tracks.
- `ALPR_VLM_FALLBACK_ENABLED=true`: queues a crop after 3 consecutive low-confidence OCR reads for asynchronous Ollama/Gemini verification.

### Prometheus

Use `histogram_quantile(0.95, sum by (le) (rate(alpr_inference_duration_seconds_bucket[5m])))`
for inference p95. Consensus rate divides confirmed OCR observations by all OCR track observations.

## Edge AI Benchmarks (CPU, CUDA FP16 & NVIDIA TensorRT 10.16 FP16)

![traffic-alpr-vision Edge AI Benchmark](benchmarks/results/edge_benchmark.png)

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (Driver `570.195.03`, CUDA `12.4`, cuDNN `90100`, **TensorRT `10.16.1.11`**, `sm89`) and **13th Gen Intel(R) Core(TM) i9-13900HX** with `onnxruntime 1.24.4` and `torch 2.6.0+cu124`.

### 1. Single-Stream Batch=1 & Batch=8 GPU Scaling

| Detector | CPU FP32 p50 (b=1) | CUDA FP16 p50 (b=1) | **TensorRT FP16 p50 (b=1)** | CUDA FP16 (b=8) | **TensorRT FP16 (b=8)** | TRT Parity IoU |
|---|---:|---:|---:|---:|---:|---:|
| `vehicle_detector` | 64.58 ms (15.5 FPS) | 7.26 ms (137.8 FPS) | **3.05 ms (327.9 FPS)** | 228.3 FPS | **516.0 FPS** (1.94 ms/f) | 0.9995 |
| `license_plate_detector` | 26.25 ms (38.1 FPS) | 4.60 ms (217.6 FPS) | **1.84 ms (544.8 FPS)** | 494.5 FPS | **969.3 FPS** (1.03 ms/f) | 0.9979 |

*TensorRT FP16 delivers **21.2×** speedup over CPU FP32 and **2.38×** over CUDA FP16 on `vehicle_detector` (batch=1), and **2.50×** over CUDA FP16 on `license_plate_detector` while preserving `0.9979–0.9995` FP32 box parity IoU.*

### 2. Multi-Stream Concurrency Scaling (Vehicle + Plate + ByteTrackLite E2E)

| Concurrent Streams | Backend / Prec | Aggregate FPS | Per-Stream FPS | Latency p50 (ms) | Latency p95 (ms) | Peak GPU VRAM (MB) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `CUDAExecutionProvider` FP16 | 38.8 | 38.8 | 21.72 | 52.97 | 345.9 |
| 2 | `CUDAExecutionProvider` FP16 | 37.3 | 18.6 | 46.72 | 72.42 | 345.9 |
| 4 | `CUDAExecutionProvider` FP16 | 33.5 | 8.4 | 116.32 | 156.56 | 345.9 |
| **1** | **`TensorrtExecutionProvider` FP16** | **74.9** | **74.9** | **13.14** | **14.75** | **333.9** |
| **2** | **`TensorrtExecutionProvider` FP16** | **55.6** | **27.8** | **32.12** | **50.86** | **333.9** |
| **4** | **`TensorrtExecutionProvider` FP16** | **43.2** | **10.8** | **83.96** | **125.09** | **333.9** |

### 3. Reproducing NVIDIA TensorRT FP16 Benchmarks

- **Local CUDA 12 Python env (`ort_tensorrt_ep`, verified on TensorRT `10.16.1.11`):**
  ```bash
  pip install --extra-index-url https://pypi.nvidia.com "tensorrt-cu12>=10.0,<11.0"
  export LD_LIBRARY_PATH=$(python -c 'import tensorrt_libs, os; print(os.path.dirname(tensorrt_libs.__file__))'):$LD_LIBRARY_PATH
  PYTHONPATH=src python benchmarks/benchmark_edge.py
  ```
- **Or via NVIDIA TensorRT Edge Docker target (`Dockerfile.edge --target edge-tensorrt`):**
  ```bash
  docker build -f Dockerfile.edge --target edge-tensorrt -t traffic-alpr-edge:trt .
  docker run --rm --gpus all -v $(pwd)/weights:/app/weights -v $(pwd)/benchmarks:/app/benchmarks \
    traffic-alpr-edge:trt python benchmarks/benchmark_edge.py
  ```

## Tracking, Cross-Camera ReID & ALPR Evaluation

### 1. Multi-Object Tracking & Cross-Camera ReID (`eval/eval_tracking.py`)

Measured on the built-in 3-camera sequence fixture (180 frames, 1,290 GT boxes, 8 vehicles including trajectory crossings, 3-frame occlusions, low-confidence drops, cross-camera lighting shifts, a hard similar-color vehicle pair, and 62.5% confirmed plate availability):

| Tracker / Sequence | MOTA | MOTP | IDF1 | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| `ByteTrackLite` (Overall, 3 cameras) | **96.74%** | 0.960 | **98.35%** | **0** | 6 | 36 |

| Cross-Camera Linking Mode | Visual ReID Rank-1 / mAP | Global ID F1 | Vehicle Consistency | Pairwise Link F1 |
|---|---:|---:|---:|---:|
| Appearance + Spatio-Temporal (`LightweightAppearanceExtractor`) | 75.00% / 75.62% | 70.83% | 50.00% | 66.67% |
| **Appearance + Confirmed Plate Boost** | 75.00% / 75.62% | **87.50%** | **75.00%** | **82.61%** |

Evaluate directly against standard MOTChallenge ground-truth CSV files (`frame,id,bb_left,bb_top,bb_width,bb_height,conf,...`):

```bash
PYTHONPATH=src python eval/eval_tracking.py --mode mot --gt-mot /path/to/gt.txt --pred-mot /path/to/pred.txt
```

### 2. Multi-Frame Plate OCR Consensus (`eval/eval_alpr.py`)

Served OCR uses a confirmed read when available and falls back to the highest-confidence read otherwise.

| OCR condition | Frames | First-frame CER | Best single CER | Served CER | Exact confirmed acc |
|---|---:|---:|---:|---:|---:|
| clean | 196 | 8.04% | 7.59% | **4.02%** | 92.86% |
| night_low_light | 196 | 21.43% | 13.84% | **9.82%** | 71.43% |
| motion_blur | 196 | 85.71% | 29.02% | **29.02%** | 21.43% |
| rain_streaks | 196 | 8.48% | 6.70% | **4.02%** | 92.86% |
| night_plus_rain | 196 | 37.05% | 8.04% | **7.59%** | 67.86% |

### Reproducing All Tests, Benchmarks & Evaluations

```bash
PYTHONPATH=src python -m pytest -v
PYTHONPATH=src python eval/eval_alpr.py
PYTHONPATH=src python eval/eval_tracking.py
PYTHONPATH=src python benchmarks/benchmark_edge.py
```

Full JSON/Markdown artifacts are stored in [edge_benchmark.md](benchmarks/results/edge_benchmark.md),
[tracking_report.md](eval/results/tracking_report.md), and [report.md](eval/results/report.md).

## Known Limitations & Future Work

- **Multi-Stream Serialization Overhead:** Under 2–4 concurrent streams in Python, per-stream batch=1 synchronization and CPU preprocessing/tracking cap end-to-end throughput at `43.2–55.6` aggregate FPS (even though batched TensorRT FP16 reaches `516–969` FPS); moving to cross-stream dynamic batching or NVIDIA DeepStream (`nvinfer`) is the natural next scaling step.
- **Synthetic vs. Real-World MTMC / ALPR Benchmarks:** Both the 3-camera tracking/ReID fixture (`eval/eval_tracking.py`) and rendered OCR corpus (`eval/eval_alpr.py`) are deterministic synthetic/controlled benchmarks. Production generalization requires evaluating on independently annotated multi-camera traffic videos (e.g., AI City Challenge / CityFlow) using `--mode mot`.
- **Lightweight Histogram ReID Ceiling:** The default zero-weight `LightweightAppearanceExtractor` is fast on CPU (<0.5 ms/crop) but degrades on visually similar vehicles under severe night/viewpoint shifts (75.0% Rank-1 on the fixture). For dense urban deployments without reliable plate reads, supply a lightweight ONNX ReID model (e.g., OSNet / FastReID) via `ALPR_REID_MODEL`.
- **Single-Worker Stateful Tracking & Buffers:** Camera tracker sessions, ReID gallery, and stream/webhook buffers are in-memory per process; run a single API worker for stateful tracking or move session/gallery state to Redis for horizontal scaling.
- **Adverse OCR Conditions:** Extreme headlight glare, oblique angles, and persistent motion blur can still erase character evidence across an entire consensus window, and optional VLM fallback remains subject to hallucination/model errors.

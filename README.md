# traffic-alpr-vision

Edge traffic monitoring with ONNX Runtime vehicle and plate detection, per-camera
ByteTrack-Lite tracking, and confidence-weighted Vietnamese plate OCR.

```mermaid
flowchart LR
    rtsp[RTSP or video file] --> buffer[Bounded latest-frame buffer]
    http[POST /predict/frame] --> tracker
    buffer --> tracker[Per-camera ByteTrack and ONNX detection]
    tracker --> ocr[Tesseract and sliding OCR vote]
    ocr --> db[(SQLite track history)]
    ocr -->|Repeated low-confidence OCR| vlm[Ollama worker]
    vlm --> db
    db -->|New tracks| twin[Digital Twin webhook worker]
    db --> ui[History and camera WebApp]
    tracker --> prometheus[Prometheus metrics]
```

## Quickstart

```bash
docker compose up --build
```

The existing Compose stack uses the NVIDIA runtime. Its WebApp is on port 7863
and the ALPR API is on port 7862. For a CPU host with Python dependencies and
Tesseract installed, run `ALPR_DEVICE=cpu PYTHONPATH=src uvicorn traffic_alpr_vision.api.app:app --port 7862`.

```bash
curl -F file=@data/assets/demo.jpg 'http://localhost:7862/predict/frame?camera_id=demo'
curl 'http://localhost:7862/history?camera_id=demo'
```

Use the same camera ID for consecutive frames. The response retains
`license_plate` and includes `confirmed_plate`, `vote_count` and
`stability_score`. The default seven-frame window weights exact strings and
individual characters. `vote_count` is the smallest amount of supporting
frame evidence at any character position. A provisional plate is available
from single-frame OCR while the window collects evidence.

SQLite assigns durable IDs per camera and keeps one visible row for each
stream track. The migration retains older duplicates on disk and shows the
strongest historical observation. Independent image uploads and manual VLM
requests keep separate events.

Export values from [.env.example](.env.example) through your deployment
configuration. Set `ALPR_API_KEY` to require `X-API-Key` for inference,
history, camera controls, and Prometheus. The WebApp can send that header
using its API key field. Set `ALPR_STREAM_SOURCES` to a JSON object mapping
camera IDs to file paths or RTSP URLs. Set `CAMERA_DISTRICT_MAP` to map those
IDs to Twin districts and `TWIN_INGEST_URL` to the full `/ingest/telemetry`
URL. The Twin webhook sends a vehicle count under `traffic_flow` and includes track IDs and vehicle types.

Automatic Ollama verification is opt-in and requires history persistence.
The worker queues a crop after three low-confidence reads and updates the
original row while stronger OCR evidence is absent.

### Prometheus

Use `histogram_quantile(0.95, sum by (le) (rate(alpr_inference_duration_seconds_bucket[5m])))`
for inference p95. Substitute `0.50` or `0.99` for the other quantiles. Consensus
rate divides confirmed OCR observations by all OCR track observations.

## Evaluation and benchmark

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** and **13th Gen Intel(R) Core(TM) i9-13900HX** with ONNX Runtime (`CPUExecutionProvider` and `CUDAExecutionProvider`) and Tesseract 5.2.0.

| Detector | CPU FP32 p50 / p95 (b=1) | CUDA FP32 p50 / p95 (b=1) | CUDA FP16 p50 / p95 (b=1) | CUDA FP16 batch=8 |
|---|---:|---:|---:|---:|
| vehicle_detector | 65.62 / 67.14 ms (15.2 FPS) | 8.39 / 9.35 ms (119.2 FPS) | 7.23 / 7.38 ms (138.4 FPS) | **229.7 FPS** (4.35 ms/frame) |
| license_plate_detector | 25.70 / 26.03 ms (38.9 FPS) | 3.85 / 3.97 ms (259.8 FPS) | 4.11 / 4.27 ms (243.1 FPS) | **500.2 FPS** (2.00 ms/frame) |

Served OCR uses a confirmed read when available and falls back to the highest-confidence read otherwise.

| OCR condition | Frames | First-frame CER | Best single CER | Served CER | Exact confirmed acc |
|---|---:|---:|---:|---:|---:|
| clean | 196 | 8.04% | 7.59% | **4.02%** | 92.86% |
| night_low_light | 196 | 21.43% | 13.84% | **9.82%** | 71.43% |
| motion_blur | 196 | 85.71% | 29.02% | **29.02%** | 21.43% |
| rain_streaks | 196 | 8.48% | 6.70% | **4.02%** | 92.86% |
| night_plus_rain | 196 | 37.05% | 8.04% | **7.59%** | 67.86% |

Reproduce the measurements with the shipped ONNX models and Tesseract.

```bash
PYTHONPATH=src python -m pytest
PYTHONPATH=src python eval/eval_alpr.py
PYTHONPATH=src python benchmarks/benchmark_edge.py
```

Full results and example OCR misses are in the [evaluation report](eval/results/report.md)
and [edge benchmark](benchmarks/results/edge_benchmark.md).

## Known Limitations & Future Work

- Labeled OCR tracks use controlled, rendered crops. Detector retention uses
  the two camera photos in the repository. Field CER requires independently
  annotated videos from more cameras and real adverse weather.
- Glare, oblique angles, and persistent blur can erase evidence across an entire
  window. Optional Ollama verification remains subject to model errors.
- The stream and webhook buffers are memory-resident. Retrying a request after
  a response timeout can duplicate telemetry until the receiver enforces event
  idempotency. Use one ALPR worker for stateful camera tracking.

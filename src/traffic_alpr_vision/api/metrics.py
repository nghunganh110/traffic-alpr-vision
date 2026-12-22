"""Process-local metrics. Obtain latency quantiles via histogram_quantile in PromQL."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

registry = CollectorRegistry()
requests = Counter("alpr_http_requests_total", "HTTP responses by route and status",
                   ("method", "route", "status"), registry=registry)
inference = Histogram("alpr_inference_duration_seconds", "Frame inference wall-clock latency",
                      buckets=(.01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10), registry=registry)
active_cameras = Gauge("alpr_active_cameras", "Number of active tracker sessions", registry=registry)
consensus = Counter("alpr_ocr_consensus_observations_total", "Track observations by OCR consensus status",
                    ("confirmed",), registry=registry)
vlm = Counter("alpr_vlm_fallback_total", "Automatic Ollama fallback outcomes",
              ("outcome",), registry=registry)

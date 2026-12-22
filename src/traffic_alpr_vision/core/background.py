"""Bounded workers for optional Ollama and Digital Twin integrations."""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class BackgroundWorker:
    def __init__(self, name: str, capacity: int) -> None:
        self.jobs: queue.Queue[Callable[[], None]] = queue.Queue(maxsize=max(1, capacity))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, job: Callable[[], None]) -> bool:
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            logger.warning("alpr_background_queue_full", extra={"worker": self._thread.name})
            return False
        return True

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=6)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                job()
            except Exception:
                logger.exception("alpr_background_job_failed", extra={"worker": self._thread.name})
            finally:
                self.jobs.task_done()


def deliver_telemetry(url: str, key: str, rows: list[dict], timeout: float = 1.0) -> bool:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-Internal-Key"] = key
    request = Request(url, data=json.dumps(rows).encode(), headers=headers, method="POST")
    for attempt in range(2):
        try:
            with urlopen(request, timeout=timeout):
                return True
        except HTTPError as exc:
            if exc.code < 500 and exc.code not in {408, 429}:
                break
        except (URLError, TimeoutError):
            pass
        if attempt == 0:
            time.sleep(0.1)
    logger.warning("alpr_twin_delivery_failed", extra={"row_count": len(rows)})
    return False

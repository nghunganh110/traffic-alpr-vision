"""Independent capture and inference with a bounded latest-frame buffer."""
from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class LatestFrameBuffer:
    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError("Frame buffer size must be positive")
        self._frames: deque[np.ndarray] = deque(maxlen=size)
        self._changed = threading.Condition()
        self._closed = False
        self.dropped = 0

    def put(self, frame: np.ndarray) -> None:
        with self._changed:
            if self._closed:
                return
            self.dropped += int(len(self._frames) == self._frames.maxlen)
            self._frames.append(frame)
            self._changed.notify()

    def take(self) -> np.ndarray | None:
        with self._changed:
            self._changed.wait_for(lambda: self._frames or self._closed)
            return self._frames.popleft() if self._frames else None

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()


class StreamWorker:
    def __init__(self, camera_id: str, source: str, process: Callable[[str, np.ndarray], object],
                 *, queue_size: int = 4, reconnect_delay: float = 2.0) -> None:
        self.camera_id = camera_id
        self.source = source
        self.process = process
        self.reconnect_delay = reconnect_delay
        self.buffer = LatestFrameBuffer(queue_size)
        self._stop = threading.Event()
        self._producer = threading.Thread(target=self._produce, name="alpr-capture", daemon=True)
        self._consumer = threading.Thread(target=self._consume, name="alpr-inference", daemon=True)

    def start(self) -> None:
        self._consumer.start()
        self._producer.start()

    def stop(self) -> None:
        self._stop.set()
        self.buffer.close()
        self.join(timeout=6)

    def join(self, timeout: float | None = None) -> None:
        self._producer.join(timeout)
        self._consumer.join(timeout)

    def _produce(self) -> None:
        live = self.source.lower().startswith(("rtsp://", "rtsps://"))
        try:
            while not self._stop.is_set():
                capture = (cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ]) if live else cv2.VideoCapture(self.source))
                try:
                    if not capture.isOpened():
                        logger.warning("alpr_capture_unavailable", extra={"camera_id": self.camera_id})
                    while capture.isOpened() and not self._stop.is_set():
                        ok, frame = capture.read()
                        if not ok:
                            break
                        self.buffer.put(frame)
                finally:
                    capture.release()
                if not live or self._stop.wait(self.reconnect_delay):
                    break
        finally:
            self.buffer.close()

    def _consume(self) -> None:
        while not self._stop.is_set():
            frame = self.buffer.take()
            if frame is None:
                break
            try:
                self.process(self.camera_id, frame)
            except Exception:
                logger.exception("alpr_stream_processing_failed", extra={"camera_id": self.camera_id})

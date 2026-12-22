"""Lightweight two-stage ByteTrack multi-object tracker with pure-NumPy 8-state Kalman Filter.

Zero `filterpy` dependency. Combines:
1. Pure-NumPy constant-velocity Kalman Filter over state `[cx, cy, w, h, vx, vy, vw, vh]`
   so fast-moving vehicles remain accurately predicted across 3-5+ occluded frames.
2. ByteTrack's two-stage Hungarian IoU association:
   - Stage 1: match active/lost tracks against high-confidence detections (`score >= track_thresh`).
   - Stage 2: match remaining tracks against low-confidence detections (`low_thresh <= score < track_thresh`)
     to preserve `track_id` through partial occlusion, motion blur, or low-light confidence drops.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)[:, None, :]
    b = np.asarray(boxes_b, dtype=np.float32)[None, :, :]

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter_area
    return np.where(union > 1e-6, inter_area / np.maximum(union, 1e-6), 0.0)


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = state[:4]
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


class _KalmanBoxTrack:
    """8-state constant-velocity Kalman Filter track: [cx, cy, w, h, vx, vy, vw, vh]."""

    _F = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0
    _H = np.eye(4, 8, dtype=np.float64)
    _Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.05, 0.05]).astype(np.float64)
    _R = np.diag([4.0, 4.0, 4.0, 4.0]).astype(np.float64)
    _I8 = np.eye(8, dtype=np.float64)

    def __init__(self, track_id: int, bbox: np.ndarray, score: float) -> None:
        self.track_id = int(track_id)
        self.score = float(score)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        z = _xyxy_to_cxcywh(bbox)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 25.0, 25.0]).astype(np.float64)

    @property
    def bbox(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.x)

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        # Prevent predicted box width/height from collapsing during occlusion
        if self.x[2] + self.x[6] <= 1.0:
            self.x[6] = 0.0
        if self.x[3] + self.x[7] <= 1.0:
            self.x[7] = 0.0
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + self._Q
        return self.bbox

    def update(self, bbox: np.ndarray, score: float) -> None:
        z = _xyxy_to_cxcywh(bbox)
        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + self._R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (self._I8 - K @ self._H) @ self.P
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0


class ByteTrackLite:
    """Two-stage IoU + Pure-NumPy Kalman Filter multi-object tracker for edge ALPR."""

    def __init__(
        self,
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        match_thresh: float = 0.3,
        low_match_thresh: float = 0.25,
        max_age: int = 30,
        min_hits: int = 1,
        track_id_factory: Callable[[], int] | None = None,
    ) -> None:
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.low_match_thresh = low_match_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.track_id_factory = track_id_factory
        self._tracks: list[_KalmanBoxTrack] = []
        self._next_id: int = 1
        self.frame_count: int = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.frame_count = 0

    @property
    def retained_track_ids(self) -> set[int]:
        return {track.track_id for track in self._tracks}

    @staticmethod
    def _associate(
        track_boxes: np.ndarray,
        det_boxes: np.ndarray,
        iou_threshold: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if len(track_boxes) == 0:
            return [], [], list(range(len(det_boxes)))
        if len(det_boxes) == 0:
            return [], list(range(len(track_boxes))), []

        iou = _iou_matrix(track_boxes, det_boxes)
        row_ind, col_ind = linear_sum_assignment(1.0 - iou)

        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if iou[r, c] >= iou_threshold:
                matches.append((int(r), int(c)))
                matched_tracks.add(int(r))
                matched_dets.add(int(c))

        unmatched_tracks = [i for i in range(len(track_boxes)) if i not in matched_tracks]
        unmatched_dets = [j for j in range(len(det_boxes)) if j not in matched_dets]
        return matches, unmatched_tracks, unmatched_dets

    def update(self, detections: np.ndarray) -> np.ndarray:
        """Update tracks with detections of shape (N, 5) [x1,y1,x2,y2,score] or (N, 4).

        Returns an array of shape (M, 5): [x1, y1, x2, y2, track_id].
        """
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float32)
        if dets.size == 0:
            dets = np.empty((0, 5), dtype=np.float32)
        elif dets.ndim == 1:
            dets = dets.reshape(1, -1)

        if dets.shape[1] == 4:
            scores = np.ones((dets.shape[0], 1), dtype=np.float32)
            dets = np.hstack([dets, scores])

        # Kalman predict step projects all active + coasting tracks forward
        for track in self._tracks:
            track.predict()

        high_mask = dets[:, 4] >= self.track_thresh
        low_mask = (dets[:, 4] >= self.low_thresh) & (~high_mask)
        high_dets = dets[high_mask]
        low_dets = dets[low_mask]

        # Stage 1: match Kalman-predicted tracks with high-confidence detections
        track_boxes = (
            np.stack([t.bbox for t in self._tracks], axis=0)
            if self._tracks
            else np.empty((0, 4), dtype=np.float32)
        )
        matches_1, unmatched_t_idx, unmatched_high_idx = self._associate(
            track_boxes, high_dets[:, :4], self.match_thresh
        )
        for t_idx, d_idx in matches_1:
            self._tracks[t_idx].update(high_dets[d_idx, :4], float(high_dets[d_idx, 4]))

        # Stage 2: match remaining tracks with low-confidence detections
        if unmatched_t_idx and len(low_dets) > 0:
            rem_boxes = np.stack([self._tracks[i].bbox for i in unmatched_t_idx], axis=0)
            matches_2, _, _ = self._associate(
                rem_boxes, low_dets[:, :4], self.low_match_thresh
            )
            for local_t_idx, d_idx in matches_2:
                real_t_idx = unmatched_t_idx[local_t_idx]
                self._tracks[real_t_idx].update(low_dets[d_idx, :4], float(low_dets[d_idx, 4]))

        # Initialize new tracks for unmatched high-confidence detections
        for d_idx in unmatched_high_idx:
            self._tracks.append(
                _KalmanBoxTrack(
                    track_id=self.track_id_factory() if self.track_id_factory else self._next_id,
                    bbox=high_dets[d_idx, :4].copy(),
                    score=float(high_dets[d_idx, 4]),
                )
            )
            self._next_id += 1

        # Prune tracks that exceeded max_age without measurement update
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]

        outputs = [
            np.array([*t.bbox, float(t.track_id)], dtype=np.float64)
            for t in self._tracks
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]
        if not outputs:
            return np.empty((0, 5), dtype=np.float32)
        return np.stack(outputs, axis=0)

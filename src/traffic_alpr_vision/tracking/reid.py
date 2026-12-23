"""Lightweight Cross-Camera Vehicle Re-Identification (ReID) & Global ID Manager.

Supports pluggable appearance feature extractors:
1. `LightweightAppearanceExtractor` (default, zero-weight OpenCV/NumPy spatial HSV+LAB+HOG)
2. `OnnxReIDExtractor` (optional lightweight ONNX Runtime ReID model, e.g. OSNet/FastReID)
3. `TorchReIDExtractor` (optional PyTorch / TorchScript ReID backbone)

Links local `(camera_id, track_id)` tracks across cameras into a unified `global_id`
using L2-normalized cosine similarity, configurable spatio-temporal transition windows,
and optional confirmed license plate consistency boost / mismatch gating.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from traffic_alpr_vision.core.plate_consensus import normalize_plate

logger = logging.getLogger(__name__)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not math.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D embeddings in [-1.0, 1.0]."""
    va = _l2_normalize(a)
    vb = _l2_normalize(b)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


class FeatureExtractor(Protocol):
    """Protocol for pluggable vehicle appearance embedding extractors."""

    def extract(self, crop: np.ndarray) -> np.ndarray | None:
        """Extract an L2-normalized 1-D float32 appearance embedding from a BGR crop."""


class LightweightAppearanceExtractor:
    """Zero-weight edge appearance descriptor combining spatial HSV/LAB color + gradient HOG.

    Designed for edge deployments without external ReID weights (<0.5 ms/crop on CPU):
    - Applies inner crop focusing (trims outer 8% road/background border).
    - Applies illumination-robust LAB L-channel normalization before extracting histograms.
    - Extracts 3 horizontal stripes (roof/cabin, body/doors, lower bumper/wheels) of HSV + AB
      chrominance histograms plus a 2x2 spatial Sobel gradient orientation histogram.
    """

    def __init__(self, width: int = 96, height: int = 96) -> None:
        self.width = int(width)
        self.height = int(height)

    def extract(self, crop: np.ndarray) -> np.ndarray | None:
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return None
        if crop.ndim != 3 or crop.shape[2] < 3:
            return None
        h, w = crop.shape[:2]
        if h < 8 or w < 8:
            return None

        # Trim small outer background margin while preserving vehicle silhouette
        my = max(0, int(h * 0.08))
        mx = max(0, int(w * 0.08))
        inner = crop[my : h - my, mx : w - mx, :3] if (h - 2 * my >= 8 and w - 2 * mx >= 8) else crop[:, :, :3]
        resized = cv2.resize(inner, (self.width, self.height), interpolation=cv2.INTER_AREA)

        # Illumination normalization in LAB space for cross-camera lighting invariance
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_mean = float(np.mean(l_ch))
        l_std = max(12.0, float(np.std(l_ch)))
        l_norm = np.clip((l_ch.astype(np.float32) - l_mean) * (40.0 / l_std) + 128.0, 0, 255).astype(np.uint8)
        norm_bgr = cv2.cvtColor(cv2.merge([l_norm, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)

        features: list[np.ndarray] = []

        # 3 horizontal stripes (upper/middle/lower vehicle body) for spatial layout discrimination
        stripe_edges = np.linspace(0, self.height, 4, dtype=int)
        for i in range(3):
            y0, y1 = int(stripe_edges[i]), int(stripe_edges[i + 1])
            hsv_strip = hsv[y0:y1, :]
            lab_strip = lab[y0:y1, :]

            h_hist = cv2.calcHist([hsv_strip], [0], None, [12], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv_strip], [1], None, [6], [0, 256]).flatten()
            a_hist = cv2.calcHist([lab_strip], [1], None, [8], [0, 256]).flatten()
            b_hist = cv2.calcHist([lab_strip], [2], None, [8], [0, 256]).flatten()

            for hist, weight in ((h_hist, 1.4), (s_hist, 0.9), (a_hist, 1.2), (b_hist, 1.2)):
                total = float(np.sum(hist))
                if total > 0:
                    hist = (hist / total) * weight
                features.append(hist.astype(np.float32))

        # 2x2 spatial gradient orientation histogram (structural shape cue)
        gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang = np.mod(ang, 180.0)

        half_h, half_w = self.height // 2, self.width // 2
        for sy in (slice(0, half_h), slice(half_h, self.height)):
            for sx in (slice(0, half_w), slice(half_w, self.width)):
                cell_hist, _ = np.histogram(
                    ang[sy, sx].ravel(),
                    bins=8,
                    range=(0.0, 180.0),
                    weights=mag[sy, sx].ravel(),
                )
                cell_sum = float(np.sum(cell_hist))
                if cell_sum > 1e-6:
                    cell_hist = (cell_hist / cell_sum) * 0.7
                features.append(cell_hist.astype(np.float32))

        # Coarse aspect ratio cue (sedan vs truck vs motorcycle)
        aspect = float(np.clip(w / max(1.0, float(h)), 0.25, 4.0)) / 4.0
        features.append(np.array([aspect * 0.35, (1.0 - aspect) * 0.35], dtype=np.float32))

        return _l2_normalize(np.concatenate(features, axis=0))


class OnnxReIDExtractor:
    """Optional lightweight ONNX Runtime ReID embedding extractor (e.g., OSNet / FastReID)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[Any] | None = None,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        import onnxruntime as ort

        self.model_path = str(model_path)
        self.providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=self.providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        self.input_height = inp.shape[2] if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 256
        self.input_width = inp.shape[3] if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 128
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self._lock = threading.Lock()

    def extract(self, crop: np.ndarray) -> np.ndarray | None:
        if crop is None or crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = norm.transpose(2, 0, 1)[np.newaxis, :, :, :].astype(np.float32)
        with self._lock:
            out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return _l2_normalize(out)


class TorchReIDExtractor:
    """Optional PyTorch / TorchScript appearance embedding extractor."""

    def __init__(
        self,
        model: Any,
        *,
        input_size: tuple[int, int] = (256, 128),
        device: str = "cpu",
    ) -> None:
        import torch

        self.torch = torch
        self.device = device
        self.input_height, self.input_width = input_size
        if isinstance(model, (str, Path)):
            self.model = torch.jit.load(str(model), map_location=device)
        else:
            self.model = model
        self.model.eval()
        self.mean = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)

    def extract(self, crop: np.ndarray) -> np.ndarray | None:
        if crop is None or crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = self.torch.from_numpy(norm.transpose(2, 0, 1)[np.newaxis, :, :, :]).to(self.device)
        with self.torch.no_grad():
            feat = self.model(tensor)
        return _l2_normalize(feat.detach().cpu().numpy())


def build_feature_extractor(
    model_path: str | Path | None = None,
    *,
    providers: list[Any] | None = None,
    device: str = "cpu",
) -> FeatureExtractor:
    """Factory returning ONNX/PyTorch ReID extractor if configured, else lightweight histogram extractor."""
    if model_path:
        path = Path(model_path)
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".onnx":
                return OnnxReIDExtractor(path, providers=providers)
            if suffix in {".pt", ".pth", ".ts"}:
                return TorchReIDExtractor(path, device=device)
        logger.warning("ReID model path '%s' not found or unsupported; falling back to LightweightAppearanceExtractor", model_path)
    return LightweightAppearanceExtractor()


@dataclass
class GlobalIdentity:
    """Tracked cross-camera physical vehicle identity in the ReID gallery."""

    global_id: str
    embedding: np.ndarray | None = None
    confirmed_plate: str | None = None
    vehicle_type: str | None = None
    last_camera_id: str = ""
    last_seen: float = 0.0
    cameras_seen: list[str] = field(default_factory=list)
    track_links: set[tuple[str, int]] = field(default_factory=set)
    observations: int = 0


class CrossCameraReIDManager:
    """Thread-safe cross-camera Global ID linker using appearance + spatio-temporal + plate cues."""

    def __init__(
        self,
        *,
        extractor: FeatureExtractor | None = None,
        similarity_threshold: float = 0.68,
        min_transition_s: float = 0.0,
        max_transition_s: float = 120.0,
        camera_transitions: dict[tuple[str, str], tuple[float, float]] | None = None,
        plate_boost: float = 0.35,
        plate_mismatch_penalty: float = 0.60,
        type_mismatch_penalty: float = 0.12,
        ema_alpha: float = 0.25,
        max_identities: int = 2000,
        id_prefix: str = "G-",
        initial_counter: int = 0,
    ) -> None:
        if max_identities < 1:
            raise ValueError("max_identities must be positive")
        if max_transition_s < min_transition_s or min_transition_s < 0:
            raise ValueError("Invalid spatio-temporal transition window")
        self.extractor: FeatureExtractor = extractor or LightweightAppearanceExtractor()
        self.similarity_threshold = float(similarity_threshold)
        self.min_transition_s = float(min_transition_s)
        self.max_transition_s = float(max_transition_s)
        self.camera_transitions = dict(camera_transitions or {})
        self.plate_boost = float(plate_boost)
        self.plate_mismatch_penalty = float(plate_mismatch_penalty)
        self.type_mismatch_penalty = float(type_mismatch_penalty)
        self.ema_alpha = float(ema_alpha)
        self.max_identities = int(max_identities)
        self.id_prefix = id_prefix

        self._lock = threading.Lock()
        self._counter = int(initial_counter)
        self._identities: dict[str, GlobalIdentity] = {}
        self._track_to_global: dict[tuple[str, int], str] = {}
        self._plate_to_global: dict[str, str] = {}

    def _window_for(self, src_cam: str, dst_cam: str) -> tuple[float, float]:
        if (src_cam, dst_cam) in self.camera_transitions:
            return self.camera_transitions[(src_cam, dst_cam)]
        return self.min_transition_s, self.max_transition_s

    def _allocate_global_id_locked(self) -> str:
        self._counter += 1
        return f"{self.id_prefix}{self._counter:06d}"

    def _evict_if_needed_locked(self) -> None:
        while len(self._identities) >= self.max_identities:
            oldest_gid = min(self._identities, key=lambda gid: self._identities[gid].last_seen)
            ident = self._identities.pop(oldest_gid)
            for key in ident.track_links:
                if self._track_to_global.get(key) == oldest_gid:
                    del self._track_to_global[key]
            if ident.confirmed_plate and self._plate_to_global.get(ident.confirmed_plate) == oldest_gid:
                del self._plate_to_global[ident.confirmed_plate]

    def _update_identity_locked(
        self,
        ident: GlobalIdentity,
        camera_id: str,
        track_id: int,
        embedding: np.ndarray | None,
        norm_plate: str | None,
        vehicle_type: str | None,
        now: float,
    ) -> None:
        if embedding is not None and np.linalg.norm(embedding) > 1e-6:
            if ident.embedding is None:
                ident.embedding = _l2_normalize(embedding)
            else:
                blended = (1.0 - self.ema_alpha) * ident.embedding + self.ema_alpha * _l2_normalize(embedding)
                ident.embedding = _l2_normalize(blended)
        if norm_plate:
            ident.confirmed_plate = norm_plate
            self._plate_to_global[norm_plate] = ident.global_id
        if vehicle_type and not ident.vehicle_type:
            ident.vehicle_type = vehicle_type
        ident.last_camera_id = camera_id
        ident.last_seen = max(ident.last_seen, now)
        if camera_id not in ident.cameras_seen:
            ident.cameras_seen.append(camera_id)
        ident.track_links.add((camera_id, track_id))
        ident.observations += 1
        self._track_to_global[(camera_id, track_id)] = ident.global_id

    def assign(
        self,
        camera_id: str,
        track_id: int,
        *,
        crop: np.ndarray | None = None,
        embedding: np.ndarray | None = None,
        confirmed_plate: str | None = None,
        vehicle_type: str | None = None,
        timestamp: float | None = None,
    ) -> str:
        """Assign or update the `global_id` for `(camera_id, track_id)`."""
        cam = (camera_id or "default").strip() or "default"
        tid = int(track_id)
        now = float(time.monotonic() if timestamp is None else timestamp)
        norm_plate = normalize_plate(confirmed_plate) if confirmed_plate else None
        if norm_plate and len(norm_plate) < 5:
            norm_plate = None

        feat = _l2_normalize(embedding) if embedding is not None else None
        if feat is None and crop is not None:
            feat = self.extractor.extract(crop)

        with self._lock:
            key = (cam, tid)
            existing_gid = self._track_to_global.get(key)
            if existing_gid is not None and existing_gid in self._identities:
                current = self._identities[existing_gid]
                # If a confirmed plate just arrived and matches a previously seen cross-camera global_id
                # within the spatio-temporal window, reconcile to the earlier canonical global_id.
                if norm_plate and norm_plate in self._plate_to_global:
                    plate_gid = self._plate_to_global[norm_plate]
                    if plate_gid != existing_gid and plate_gid in self._identities:
                        target = self._identities[plate_gid]
                        if target.last_camera_id != cam:
                            min_dt, max_dt = self._window_for(target.last_camera_id, cam)
                            dt = now - target.last_seen
                            if min_dt <= dt <= max_dt:
                                self._update_identity_locked(
                                    target, cam, tid, feat, norm_plate, vehicle_type, now
                                )
                                current.track_links.discard(key)
                                return plate_gid
                self._update_identity_locked(current, cam, tid, feat, norm_plate, vehicle_type, now)
                return existing_gid

            # Score all cross-camera candidate identities within the spatio-temporal transition window
            best_gid: str | None = None
            best_score = -1.0

            for gid, cand in self._identities.items():
                if cand.last_camera_id == cam:
                    continue
                dt = now - cand.last_seen
                min_dt, max_dt = self._window_for(cand.last_camera_id, cam)
                if dt < min_dt or dt > max_dt:
                    continue

                # Appearance cosine similarity in [0, 1]
                app_sim = 0.0
                if feat is not None and cand.embedding is not None:
                    app_sim = max(0.0, cosine_similarity(feat, cand.embedding))

                score = app_sim

                # Confirmed plate consistency boost or mismatch penalty
                if norm_plate and cand.confirmed_plate:
                    if norm_plate == cand.confirmed_plate:
                        # Strong cross-camera evidence even under heavy lighting shift
                        score = max(score + self.plate_boost, self.similarity_threshold + 0.15)
                    else:
                        score -= self.plate_mismatch_penalty
                elif feat is None:
                    # Without either matching confirmed plate or appearance vector, do not blind-link
                    continue

                # Mild vehicle-type consistency check
                if vehicle_type and cand.vehicle_type and vehicle_type.lower() != cand.vehicle_type.lower():
                    score -= self.type_mismatch_penalty

                if score >= self.similarity_threshold and score > best_score:
                    best_score = score
                    best_gid = gid

            if best_gid is not None:
                matched = self._identities[best_gid]
                self._update_identity_locked(matched, cam, tid, feat, norm_plate, vehicle_type, now)
                return best_gid

            self._evict_if_needed_locked()
            new_gid = self._allocate_global_id_locked()
            ident = GlobalIdentity(global_id=new_gid, last_camera_id=cam, last_seen=now)
            self._identities[new_gid] = ident
            self._update_identity_locked(ident, cam, tid, feat, norm_plate, vehicle_type, now)
            return new_gid

    def get_global_id(self, camera_id: str, track_id: int) -> str | None:
        with self._lock:
            return self._track_to_global.get(((camera_id or "default").strip() or "default", int(track_id)))

    def list_identities(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "global_id": ident.global_id,
                    "confirmed_plate": ident.confirmed_plate,
                    "vehicle_type": ident.vehicle_type,
                    "last_camera_id": ident.last_camera_id,
                    "cameras_seen": list(ident.cameras_seen),
                    "track_count": len(ident.track_links),
                    "observations": ident.observations,
                }
                for ident in self._identities.values()
            ]

    def reset(self, camera_id: str | None = None) -> None:
        with self._lock:
            if camera_id is None:
                self._identities.clear()
                self._track_to_global.clear()
                self._plate_to_global.clear()
                return
            cam = camera_id.strip() or "default"
            stale_keys = [k for k in self._track_to_global if k[0] == cam]
            for key in stale_keys:
                gid = self._track_to_global.pop(key)
                ident = self._identities.get(gid)
                if ident is not None:
                    ident.track_links.discard(key)

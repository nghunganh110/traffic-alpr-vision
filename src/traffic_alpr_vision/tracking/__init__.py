"""Multi-object tracking and cross-camera ReID modules."""

from traffic_alpr_vision.tracking.bytetrack_lite import ByteTrackLite
from traffic_alpr_vision.tracking.reid import (
    CrossCameraReIDManager,
    FeatureExtractor,
    LightweightAppearanceExtractor,
    OnnxReIDExtractor,
    TorchReIDExtractor,
    build_feature_extractor,
    cosine_similarity,
)

__all__ = [
    "ByteTrackLite",
    "CrossCameraReIDManager",
    "FeatureExtractor",
    "LightweightAppearanceExtractor",
    "OnnxReIDExtractor",
    "TorchReIDExtractor",
    "build_feature_extractor",
    "cosine_similarity",
]

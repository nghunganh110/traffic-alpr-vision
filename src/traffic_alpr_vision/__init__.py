"""traffic-alpr-vision: Vehicle detection, multi-object tracking, cross-camera ReID, and Vietnamese ALPR toolkit."""

__version__ = "1.2.0"

from traffic_alpr_vision.core.history_store import PlateHistoryStore
from traffic_alpr_vision.core.session_manager import CameraSessionManager, OnnxEdgeALPRPipeline
from traffic_alpr_vision.core.utils import Vehicle, check_legit_plate, crop_expanded_plate
from traffic_alpr_vision.detectors.yolo.YOLOv8 import YOLOv8
from traffic_alpr_vision.tracking.bytetrack_lite import ByteTrackLite
from traffic_alpr_vision.tracking.reid import (
    CrossCameraReIDManager,
    LightweightAppearanceExtractor,
)

__all__ = [
    "ByteTrackLite",
    "CameraSessionManager",
    "CrossCameraReIDManager",
    "LightweightAppearanceExtractor",
    "OnnxEdgeALPRPipeline",
    "PlateHistoryStore",
    "Vehicle",
    "YOLOv8",
    "__version__",
    "check_legit_plate",
    "crop_expanded_plate",
]

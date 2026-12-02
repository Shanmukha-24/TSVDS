from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelPaths:
    config: Path = PROJECT_ROOT / "models" / "yolov3.cfg"
    weights: Path = PROJECT_ROOT / "models" / "yolov3.weights"
    labels: Path = PROJECT_ROOT / "models" / "coco.names"


@dataclass(frozen=True)
class DetectorSettings:
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    input_size: tuple[int, int] = (416, 416)


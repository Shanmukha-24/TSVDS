from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DetectorSettings, ModelPaths


VEHICLE_LABELS = frozenset({"car", "motorbike", "bus", "truck"})


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class YoloV3Detector:
    def __init__(
        self,
        paths: ModelPaths = ModelPaths(),
        settings: DetectorSettings = DetectorSettings(),
    ) -> None:
        missing = [
            str(path)
            for path in (paths.config, paths.weights, paths.labels)
            if not Path(path).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "YOLOv3 model files are missing:\n"
                + "\n".join(missing)
                + "\nSee the setup instructions in README.md."
            )

        self.settings = settings
        self.labels = [
            line.strip()
            for line in Path(paths.labels).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.net = cv2.dnn.readNetFromDarknet(str(paths.config), str(paths.weights))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        layer_names = self.net.getLayerNames()
        output_layers = self.net.getUnconnectedOutLayers().reshape(-1)
        self.output_names = [layer_names[int(index) - 1] for index in output_layers]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1 / 255.0,
            size=self.settings.input_size,
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_names)

        candidates: dict[str, list[tuple[list[int], float]]] = {}
        for output in outputs:
            for row in output:
                scores = row[5:]
                class_id = int(np.argmax(scores))
                if class_id >= len(self.labels):
                    continue
                label = self.labels[class_id]
                confidence = float(row[4] * scores[class_id])
                if (
                    label not in VEHICLE_LABELS
                    or confidence < self.settings.confidence_threshold
                ):
                    continue

                center_x = int(row[0] * width)
                center_y = int(row[1] * height)
                box_width = int(row[2] * width)
                box_height = int(row[3] * height)
                x1 = max(0, center_x - box_width // 2)
                y1 = max(0, center_y - box_height // 2)
                x2 = min(width, center_x + box_width // 2)
                y2 = min(height, center_y + box_height // 2)
                if x2 <= x1 or y2 <= y1:
                    continue
                candidates.setdefault(label, []).append(
                    ([x1, y1, x2 - x1, y2 - y1], confidence)
                )

        detections: list[Detection] = []
        for label, entries in candidates.items():
            boxes = [entry[0] for entry in entries]
            confidences = [entry[1] for entry in entries]
            kept = cv2.dnn.NMSBoxes(
                boxes,
                confidences,
                self.settings.confidence_threshold,
                self.settings.nms_threshold,
            )
            if kept is None:
                continue
            for index in np.asarray(kept).reshape(-1):
                box, confidence = entries[int(index)]
                x, y, box_width, box_height = box
                detections.append(
                    Detection(
                        label=label,
                        confidence=confidence,
                        x1=x,
                        y1=y,
                        x2=x + box_width,
                        y2=y + box_height,
                    )
                )
        return detections

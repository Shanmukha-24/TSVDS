from dataclasses import dataclass
from math import hypot
from typing import Sequence

from .detector import Detection


@dataclass(frozen=True)
class StopLine:
    start_x: float
    start_y: float
    end_x: float
    end_y: float

    def pixels(self, width: int, height: int) -> tuple[tuple[float, float], tuple[float, float]]:
        return (
            (self.start_x * width, self.start_y * height),
            (self.end_x * width, self.end_y * height),
        )


@dataclass(frozen=True)
class Violation:
    track_id: int
    label: str
    confidence: float
    detection_index: int


@dataclass
class _Track:
    track_id: int
    label: str
    center: tuple[float, float]
    confidence: float
    missed_frames: int = 0
    violation_reported: bool = False


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(
    first_start: tuple[float, float],
    first_end: tuple[float, float],
    second_start: tuple[float, float],
    second_end: tuple[float, float],
) -> bool:
    a = _orientation(first_start, first_end, second_start)
    b = _orientation(first_start, first_end, second_end)
    c = _orientation(second_start, second_end, first_start)
    d = _orientation(second_start, second_end, first_end)

    if a * b < 0 and c * d < 0:
        return True

    def on_segment(
        start: tuple[float, float],
        end: tuple[float, float],
        point: tuple[float, float],
    ) -> bool:
        return (
            min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
            and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
        )

    return (
        (a == 0 and on_segment(first_start, first_end, second_start))
        or (b == 0 and on_segment(first_start, first_end, second_end))
        or (c == 0 and on_segment(second_start, second_end, first_start))
        or (d == 0 and on_segment(second_start, second_end, first_end))
    )


class ViolationTracker:
    def __init__(
        self,
        stop_line: StopLine = StopLine(0.0, 0.68, 1.0, 0.68),
        max_match_distance: float = 120.0,
        max_missed_frames: int = 5,
    ) -> None:
        self.stop_line = stop_line
        self.max_match_distance = max_match_distance
        self.max_missed_frames = max_missed_frames
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def update(
        self,
        detections: Sequence[Detection],
        frame_shape: tuple[int, ...],
        signal_is_red: bool,
    ) -> list[Violation]:
        height, width = frame_shape[:2]
        line_start, line_end = self.stop_line.pixels(width, height)
        track_ids = list(self._tracks)
        candidates: list[tuple[float, int, int]] = []

        for detection_index, detection in enumerate(detections):
            for track_id in track_ids:
                track = self._tracks[track_id]
                if track.label != detection.label:
                    continue
                distance = hypot(
                    detection.center[0] - track.center[0],
                    detection.center[1] - track.center[1],
                )
                if distance <= self.max_match_distance:
                    candidates.append((distance, detection_index, track_id))

        matched_detections: dict[int, int] = {}
        used_tracks: set[int] = set()
        for _, detection_index, track_id in sorted(candidates):
            if detection_index not in matched_detections and track_id not in used_tracks:
                matched_detections[detection_index] = track_id
                used_tracks.add(track_id)

        for track in self._tracks.values():
            if track.track_id not in used_tracks:
                track.missed_frames += 1

        violations: list[Violation] = []
        for detection_index, detection in enumerate(detections):
            track_id = matched_detections.get(detection_index)
            if track_id is None:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._tracks[track_id] = _Track(
                    track_id=track_id,
                    label=detection.label,
                    center=detection.center,
                    confidence=detection.confidence,
                )
                continue

            track = self._tracks[track_id]
            previous_side = _orientation(line_start, line_end, track.center)
            current_side = _orientation(line_start, line_end, detection.center)
            crossed = (
                previous_side != 0
                and previous_side * current_side <= 0
                and _segments_intersect(
                    track.center, detection.center, line_start, line_end
                )
            )
            track.center = detection.center
            track.confidence = detection.confidence
            track.missed_frames = 0
            if signal_is_red and crossed and not track.violation_reported:
                track.violation_reported = True
                violations.append(
                    Violation(
                        track_id=track.track_id,
                        label=track.label,
                        confidence=detection.confidence,
                        detection_index=detection_index,
                    )
                )

        self._tracks = {
            track_id: track
            for track_id, track in self._tracks.items()
            if track.missed_frames <= self.max_missed_frames
        }
        return violations

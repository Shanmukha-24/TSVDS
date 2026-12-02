import unittest

from tsvds.detector import Detection
from tsvds.tracking import StopLine, ViolationTracker


class ViolationTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = ViolationTracker(
            stop_line=StopLine(0.0, 0.5, 1.0, 0.5),
            max_match_distance=100,
        )

    @staticmethod
    def detection(center_y: int) -> Detection:
        return Detection(
            label="car",
            confidence=0.9,
            x1=40,
            y1=center_y - 5,
            x2=60,
            y2=center_y + 5,
        )

    def test_crossing_while_red_is_reported_once_per_track(self) -> None:
        frame_shape = (100, 200, 3)
        self.assertEqual(
            self.tracker.update([self.detection(40)], frame_shape, True),
            [],
        )

        violations = self.tracker.update([self.detection(60)], frame_shape, True)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].label, "car")

        self.assertEqual(
            self.tracker.update([self.detection(70)], frame_shape, True),
            [],
        )

    def test_crossing_while_signal_is_not_red_is_not_reported(self) -> None:
        frame_shape = (100, 200, 3)
        self.tracker.update([self.detection(40)], frame_shape, False)

        self.assertEqual(
            self.tracker.update([self.detection(60)], frame_shape, False),
            [],
        )

    def test_moving_along_the_line_is_not_a_crossing(self) -> None:
        frame_shape = (100, 200, 3)
        self.tracker.update([self.detection(50)], frame_shape, True)

        self.assertEqual(
            self.tracker.update([self.detection(60)], frame_shape, True),
            [],
        )

    def test_reset_discards_previous_vehicle_position(self) -> None:
        frame_shape = (100, 200, 3)
        self.tracker.update([self.detection(40)], frame_shape, True)
        self.tracker.reset()

        self.assertEqual(
            self.tracker.update([self.detection(60)], frame_shape, True),
            [],
        )


if __name__ == "__main__":
    unittest.main()

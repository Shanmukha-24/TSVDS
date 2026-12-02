import unittest
from unittest.mock import Mock, call, patch

from tsvds.app import TrafficSignalApp
from tsvds.tracking import StopLine


class TrafficSignalControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = TrafficSignalApp.__new__(TrafficSignalApp)
        self.app._icon_image = Mock(side_effect=lambda name, color: (name, color))

    def test_video_source_selection_changes_button_style_and_icon(self) -> None:
        self.app.open_video_button = Mock()
        self.app.webcam_button = Mock()

        self.app._set_active_source("video")

        self.app.open_video_button.configure.assert_called_once_with(
            style="ActiveSource.TButton",
            image=("video", "#ffffff"),
        )
        self.app.webcam_button.configure.assert_called_once_with(
            style="Source.TButton",
            image=("camera", "#111827"),
        )

    def test_pause_resume_updates_control_and_reschedules_frames(self) -> None:
        self.app.capture = object()
        self.app.is_paused = False
        self.app.pause_button = Mock()
        self.app.status = Mock()
        self.app.total_violations = 2
        self.app.after_id = None
        self.app._schedule_frame = Mock()

        self.app.toggle_pause()

        self.assertTrue(self.app.is_paused)
        self.app.pause_button.configure.assert_called_once_with(
            text="Resume",
            image=("play", "#ffffff"),
            style="Resume.TButton",
        )
        self.app._schedule_frame.assert_not_called()

        self.app.toggle_pause()

        self.assertFalse(self.app.is_paused)
        self.app.pause_button.configure.assert_has_calls(
            [
                call(
                    text="Resume",
                    image=("play", "#ffffff"),
                    style="Resume.TButton",
                ),
                call(
                    text="Pause",
                    image=("pause", "#111827"),
                    style="Pause.TButton",
                ),
            ]
        )
        self.app._schedule_frame.assert_called_once_with()

    def test_stop_releases_capture_and_resets_selected_controls(self) -> None:
        self.app.root = Mock()
        self.app.capture = Mock()
        capture = self.app.capture
        self.app.after_id = "frame-callback"
        self.app._stream_generation = 3
        self.app.is_paused = True
        self.app.pause_button = Mock()
        self.app.open_video_button = Mock()
        self.app.webcam_button = Mock()

        self.app.stop_stream()

        self.app.root.after_cancel.assert_called_once_with("frame-callback")
        capture.release.assert_called_once_with()
        self.assertIsNone(self.app.capture)
        self.assertEqual(self.app._stream_generation, 4)
        self.app.pause_button.configure.assert_has_calls(
            [
                call(
                    text="Pause",
                    image=("pause", "#111827"),
                    style="Pause.TButton",
                ),
                call(state="disabled"),
            ]
        )
        self.assertIsNone(self.app.active_source)

    @patch("tsvds.app.filedialog.askopenfilename", return_value="traffic.mp4")
    def test_open_video_starts_selected_file(self, askopenfilename: Mock) -> None:
        self.app.start_stream = Mock()

        self.app.open_video()

        askopenfilename.assert_called_once()
        self.app.start_stream.assert_called_once_with("traffic.mp4")

    def test_webcam_button_uses_default_camera(self) -> None:
        self.app.start_stream = Mock()

        self.app.open_webcam()

        self.app.start_stream.assert_called_once_with(0)

    @patch("tsvds.app.show_summary_chart")
    def test_summary_button_uses_current_violation_counts(
        self,
        show_summary_chart: Mock,
    ) -> None:
        self.app.violation_counts = {"car": 2}

        self.app.show_summary()

        show_summary_chart.assert_called_once_with({"car": 2})

    def test_signal_and_stop_line_controls_update_state(self) -> None:
        self.app.signal_is_red = Mock()
        self.app.signal_is_red.get.return_value = True
        self.app.status = Mock()
        self.app.line_label = Mock()
        self.app.tracker = Mock()

        self.app._update_red_state()
        self.app._update_line_position("0.4")

        self.app.status.set.assert_called_once_with(
            "Signal marked red; crossings are being flagged."
        )
        self.app.line_label.configure.assert_called_once_with(text="40%")
        self.assertEqual(
            self.app.tracker.stop_line,
            StopLine(0.0, 0.4, 1.0, 0.4),
        )


if __name__ == "__main__":
    unittest.main()

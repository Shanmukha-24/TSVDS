import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .config import ModelPaths
from .detector import Detection, YoloV3Detector
from .reporting import show_summary_chart
from .tracking import StopLine, ViolationTracker


class TrafficSignalApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Traffic Signal Violation Detection System")
        self.root.minsize(900, 600)

        self.detector: YoloV3Detector | None = None
        self.capture: cv2.VideoCapture | None = None
        self.after_id: str | None = None
        self._detection_executor = ThreadPoolExecutor(max_workers=1)
        self._detection_future: Future[list[Detection]] | None = None
        self._pending_frame: np.ndarray | None = None
        self._pending_generation = 0
        self._stream_generation = 0
        self.is_paused = False
        self.active_source: str | None = None
        self.tracker = ViolationTracker()
        self.signal_is_red = tk.BooleanVar(value=False)
        self.line_position = tk.DoubleVar(value=0.68)
        self.status = tk.StringVar(value="Choose a video or connect a webcam.")
        self.violation_counts: dict[str, int] = {}
        self.total_violations = 0
        self._preview_image: ImageTk.PhotoImage | None = None
        self._icon_images: dict[tuple[str, str], ImageTk.PhotoImage] = {}

        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_widgets(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        button_styles = {
            "Source.TButton": ("#e5e7eb", "#d1d5db", "#9ca3af", "#111827"),
            "ActiveSource.TButton": ("#2563eb", "#1d4ed8", "#1e40af", "#ffffff"),
            "Pause.TButton": ("#f59e0b", "#d97706", "#b45309", "#111827"),
            "Resume.TButton": ("#16a34a", "#15803d", "#166534", "#ffffff"),
            "Stop.TButton": ("#dc2626", "#b91c1c", "#991b1b", "#ffffff"),
            "Summary.TButton": ("#0f766e", "#115e59", "#134e4a", "#ffffff"),
        }
        for name, (background, active, pressed, foreground) in button_styles.items():
            style.configure(
                name,
                background=background,
                foreground=foreground,
                font=("Segoe UI", 10, "bold"),
                padding=(12, 8),
                borderwidth=0,
            )
            style.map(
                name,
                background=[("pressed", pressed), ("active", active)],
                foreground=[("disabled", "#9ca3af")],
            )
        style.configure(
            "Signal.TCheckbutton",
            font=("Segoe UI", 10, "bold"),
            padding=(10, 7),
            background="#e5e7eb",
            foreground="#374151",
        )
        style.map(
            "Signal.TCheckbutton",
            background=[("selected", "#dc2626"), ("active", "#d1d5db")],
            foreground=[("selected", "#ffffff")],
        )

        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill=tk.X)

        self.open_video_button = ttk.Button(
            controls,
            text="Open video",
            command=self.open_video,
            image=self._icon_image("video", "#111827"),
            compound=tk.LEFT,
            style="Source.TButton",
        )
        self.open_video_button.pack(side=tk.LEFT, padx=(0, 6))
        self.webcam_button = ttk.Button(
            controls,
            text="Use webcam",
            command=self.open_webcam,
            image=self._icon_image("camera", "#111827"),
            compound=tk.LEFT,
            style="Source.TButton",
        )
        self.webcam_button.pack(side=tk.LEFT, padx=6)
        self.pause_button = ttk.Button(
            controls,
            text="Pause",
            command=self.toggle_pause,
            image=self._icon_image("pause", "#111827"),
            compound=tk.LEFT,
            style="Pause.TButton",
            state=tk.DISABLED,
        )
        self.pause_button.pack(side=tk.LEFT, padx=6)
        ttk.Button(
            controls,
            text="Stop",
            command=self.stop_stream,
            image=self._icon_image("stop", "#ffffff"),
            compound=tk.LEFT,
            style="Stop.TButton",
        ).pack(side=tk.LEFT, padx=6)
        ttk.Button(
            controls,
            text="Show summary",
            command=self.show_summary,
            image=self._icon_image("chart", "#ffffff"),
            compound=tk.LEFT,
            style="Summary.TButton",
        ).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(
            controls,
            text="Signal is red",
            variable=self.signal_is_red,
            command=self._update_red_state,
            style="Signal.TCheckbutton",
        ).pack(side=tk.RIGHT, padx=6)

        line_controls = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        line_controls.pack(fill=tk.X)
        ttk.Label(line_controls, text="Stop-line height:").pack(side=tk.LEFT)
        self.line_label = ttk.Label(line_controls, text="68%")
        self.line_label.pack(side=tk.RIGHT)
        ttk.Scale(
            line_controls,
            from_=0.25,
            to=0.9,
            variable=self.line_position,
            command=self._update_line_position,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

        self.preview = ttk.Label(self.root, anchor=tk.CENTER, text="Video preview")
        self.preview.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        ttk.Label(self.root, textvariable=self.status, padding=10).pack(fill=tk.X)

    def _icon_image(self, name: str, color: str) -> ImageTk.PhotoImage:
        key = (name, color)
        if key not in self._icon_images:
            icon = self._draw_lucide_icon(name, color)
            self._icon_images[key] = ImageTk.PhotoImage(icon, master=self.root)
        return self._icon_images[key]

    @staticmethod
    def _draw_lucide_icon(name: str, color: str) -> Image.Image:
        icon = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
        draw = ImageDraw.Draw(icon)
        stroke = 2

        if name == "video":
            draw.rounded_rectangle((2, 5, 16, 19), radius=2, outline=color, width=stroke)
            draw.line([(16, 9), (22, 6), (22, 18), (16, 15)], fill=color, width=stroke)
        elif name == "camera":
            draw.rounded_rectangle((3, 7, 21, 19), radius=3, outline=color, width=stroke)
            draw.rounded_rectangle((7, 4, 12, 8), radius=1, outline=color, width=stroke)
            draw.ellipse((9, 9, 15, 15), outline=color, width=stroke)
        elif name == "pause":
            draw.rounded_rectangle((6, 5, 10, 19), radius=1, fill=color)
            draw.rounded_rectangle((14, 5, 18, 19), radius=1, fill=color)
        elif name == "play":
            draw.polygon([(8, 5), (19, 12), (8, 19)], outline=color)
            draw.line([(8, 5), (8, 19)], fill=color, width=stroke)
        elif name == "stop":
            draw.rounded_rectangle((5, 5, 19, 19), radius=2, outline=color, width=stroke)
        elif name == "chart":
            draw.line([(4, 20), (20, 20)], fill=color, width=stroke)
            for box in ((6, 12, 9, 19), (11, 8, 14, 19), (16, 5, 19, 19)):
                draw.rounded_rectangle(box, radius=1, outline=color, width=stroke)
        else:
            raise ValueError(f"Unknown icon: {name}")

        return icon

    def _set_active_source(self, source: str | None) -> None:
        self.active_source = source
        for button, button_source, icon_name in (
            (self.open_video_button, "video", "video"),
            (self.webcam_button, "webcam", "camera"),
        ):
            selected = source == button_source
            foreground = "#ffffff" if selected else "#111827"
            button.configure(
                style="ActiveSource.TButton" if selected else "Source.TButton",
                image=self._icon_image(icon_name, foreground),
            )

    def _set_pause_button_state(self) -> None:
        paused = self.is_paused
        self.pause_button.configure(
            text="Resume" if paused else "Pause",
            image=self._icon_image(
                "play" if paused else "pause",
                "#ffffff" if paused else "#111827",
            ),
            style="Resume.TButton" if paused else "Pause.TButton",
        )

    def open_video(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choose a traffic video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*"),
            ],
        )
        if filename:
            self.start_stream(filename)

    def open_webcam(self) -> None:
        self.start_stream(0)

    def start_stream(self, source: str | int) -> None:
        self.stop_stream()
        try:
            if self.detector is None:
                self.detector = YoloV3Detector(ModelPaths())
        except (FileNotFoundError, cv2.error) as error:
            messagebox.showerror("Model unavailable", str(error))
            self.status.set("Add the YOLOv3 model files to the models folder.")
            return

        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            messagebox.showerror(
                "Video unavailable",
                f"Could not open video source: {source}",
            )
            self.status.set("Choose a readable video or check the webcam connection.")
            return

        self.capture = capture
        self._stream_generation += 1
        self._set_active_source("video" if isinstance(source, str) else "webcam")
        self.is_paused = False
        self._set_pause_button_state()
        self.pause_button.configure(state=tk.NORMAL)
        self.tracker.reset()
        self.violation_counts.clear()
        self.total_violations = 0
        self.status.set(f"Running. Violations detected: {self.total_violations}")
        self._schedule_frame()

    def _schedule_frame(self, delay_ms: int = 10) -> None:
        self.after_id = self.root.after(delay_ms, self._process_frame)

    def _process_frame(self) -> None:
        self.after_id = None
        if self.capture is None or self.detector is None:
            return

        if self._detection_future is not None:
            if not self._detection_future.done():
                self._schedule_frame(20)
                return

            future = self._detection_future
            frame = self._pending_frame
            generation = self._pending_generation
            self._detection_future = None
            self._pending_frame = None

            try:
                detections = future.result()
            except cv2.error as error:
                self.stop_stream()
                messagebox.showerror("Detection failed", str(error))
                self.status.set("Video processing stopped after a detection error.")
                return

            if generation != self._stream_generation or frame is None:
                if not self.is_paused:
                    self._schedule_frame()
                return

            self._show_detections(frame, detections)
            if not self.is_paused:
                self._schedule_frame()
            return

        if self.is_paused:
            return

        success, frame = self.capture.read()
        if not success:
            self.stop_stream()
            self.status.set(f"Video ended. Violations detected: {self.total_violations}")
            return

        self._pending_frame = frame
        self._pending_generation = self._stream_generation
        self._detection_future = self._detection_executor.submit(
            self.detector.detect, frame
        )
        self._schedule_frame(20)

    def _show_detections(
        self,
        frame: np.ndarray,
        detections: list[Detection],
    ) -> None:
        violations = self.tracker.update(
            detections,
            frame.shape,
            signal_is_red=self.signal_is_red.get(),
        )
        for violation in violations:
            self.total_violations += 1
            self.violation_counts[violation.label] = (
                self.violation_counts.get(violation.label, 0) + 1
            )

        self._draw_overlay(
            frame,
            detections,
            {violation.detection_index for violation in violations},
        )
        self._show_frame(frame)
        self.status.set(
            f"{len(detections)} vehicles in frame | "
            f"Violations detected: {self.total_violations}"
        )

    def _draw_overlay(
        self,
        frame,
        detections: list[Detection],
        violation_indices: set[int],
    ) -> None:
        height, width = frame.shape[:2]
        y = int(height * self.line_position.get())
        line_color = (0, 0, 255) if self.signal_is_red.get() else (0, 200, 255)
        cv2.line(frame, (0, y), (width - 1, y), line_color, 2)
        state = "RED" if self.signal_is_red.get() else "NOT RED"
        cv2.putText(
            frame,
            f"Signal: {state}",
            (12, max(24, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            line_color,
            2,
        )

        for index, detection in enumerate(detections):
            is_violation = index in violation_indices
            color = (0, 0, 255) if is_violation else (0, 255, 0)
            cv2.rectangle(
                frame,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                color,
                2,
            )
            label = f"{detection.label} {detection.confidence:.0%}"
            if is_violation:
                label += " VIOLATION"
            cv2.putText(
                frame,
                label,
                (detection.x1, max(18, detection.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

    def _show_frame(self, frame) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((1200, 720))
        self._preview_image = ImageTk.PhotoImage(image=image)
        self.preview.configure(image=self._preview_image, text="")

    def _update_red_state(self) -> None:
        self.status.set(
            "Signal marked red; crossings are being flagged."
            if self.signal_is_red.get()
            else "Signal is not marked red."
        )

    def _update_line_position(self, value: str) -> None:
        self.line_label.configure(text=f"{round(float(value) * 100)}%")
        self.tracker.stop_line = StopLine(
            start_x=0.0,
            start_y=float(value),
            end_x=1.0,
            end_y=float(value),
        )

    def show_summary(self) -> None:
        show_summary_chart(self.violation_counts)

    def toggle_pause(self) -> None:
        if self.capture is None:
            return

        self.is_paused = not self.is_paused
        self._set_pause_button_state()
        if self.is_paused:
            self.status.set(
                f"Paused. Violations detected: {self.total_violations}"
            )
            return

        self.status.set(f"Running. Violations detected: {self.total_violations}")
        if self.after_id is None:
            self._schedule_frame()

    def stop_stream(self) -> None:
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self._stream_generation += 1
        self.is_paused = False
        self._set_pause_button_state()
        self.pause_button.configure(state=tk.DISABLED)
        self._set_active_source(None)

    def close(self) -> None:
        self.stop_stream()
        self._detection_executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    TrafficSignalApp(root)
    root.mainloop()

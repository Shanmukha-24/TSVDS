# 🚦 Traffic Signal Violation Detection System

**A Windows desktop prototype for exploring vehicle detection and stop-line crossings in traffic video.**

---

## 📍 On this page

- [✨ Overview](#-overview)
- [⚡ Quick start](#-quick-start)
- [🧠 How crossing detection works](#-how-crossing-detection-works)
- [🎛️ App controls](#️-app-controls)
- [🔎 Understanding the preview](#-understanding-the-preview)
- [⚠️ Limitations](#️-limitations)

## ✨ Overview

The app analyzes a video file or webcam feed and:

- Detects **cars, motorbikes, buses, and trucks** with YOLOv3.
- Tracks detections between frames.
- Lets you position a horizontal stop line.
- Counts a tracked crossing only when you have manually marked the signal as red.
- Displays a chart of counted crossings by vehicle class.

| What it does | What it does **not** do |
| --- | --- |
| Detects and tracks vehicles in a live or recorded feed | Recognize whether a traffic light is red |
| Counts tracked crossings under the selected conditions | Read license plates or identify a vehicle's owner |
| Shows an in-session class summary | Save a persistent violation log or report |

## ⚡ Quick start

### 1. Check requirements

- Windows 10 or later
- Python 3.10 or 3.11
- A video file (`.mp4`, `.avi`, `.mov`, or `.mkv`) or a webcam
- YOLOv3 configuration, weights, and COCO label files

### 2. Create an environment and install dependencies

Open PowerShell in the project folder (the folder containing this README):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For Python 3.10, change `-3.11` to `-3.10`.

### 3. Get the YOLOv3 model files

Run these commands from the project folder. The weights file is large and may take a few minutes to download.

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe --fail --location --output "models\yolov3.cfg" "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"
curl.exe --fail --location --output "models\yolov3.weights" "https://pjreddie.com/media/files/yolov3.weights"
curl.exe --fail --location --output "models\coco.names" "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"
```

Your project should contain:

```text
models\
├── yolov3.cfg
├── yolov3.weights
└── coco.names
```

These are third-party model assets and are not included in the repository. Review their applicable licenses before using or redistributing them. The large weights file is excluded from Git.

### 4. Launch the desktop app

```powershell
.\.venv\Scripts\python.exe -m tsvds
```

The app opens in its own desktop window—not in a browser or a VS Code tab.

## 🧠 How crossing detection works

1. **Read a frame.** The app gets the next image from the selected video or webcam.
2. **Detect vehicles.** YOLOv3 draws boxes around recognized cars, motorbikes, buses, and trucks. The percentage beside the class name is the model's confidence for that detection.
3. **Track detections.** The app matches detections to nearby objects of the same class and remembers each track's previous center point. These temporary tracks are not verified real-world identities.
4. **Check for a crossing.** A crossing is registered when the movement between a tracked object's previous and current center intersects the stop line. Merely appearing over the line in one frame is not enough.
5. **Check the signal toggle.** If **Signal is red** is on at the time of the crossing, the event is counted and the detection is highlighted. If the toggle is off, the crossing is ignored; turning it on later does not count a past crossing.
6. **Update the summary.** The on-screen total and class chart update for counted events. Each temporary track can trigger at most one count.

> **Example:** A tracked car crosses while the red toggle is off: no count. Another tracked car crosses while the toggle is on: the total increases and that crossing frame is highlighted.

## 🎛️ App controls

| Control | Action |
| --- | --- |
| **Open video** | Choose a traffic video from your computer. |
| **Use webcam** | Start the computer's default webcam. |
| **Stop-line height** | Move the horizontal line to the location you want to monitor. |
| **Signal is red** | Manually tell the app the signal is red. Crossings count only while this is enabled. |
| **Pause / Resume** | Pause or continue the current video or webcam feed. |
| **Stop** | End the current feed. This is different from pausing. |
| **Show summary** | Open a chart of counted crossings by vehicle class. |

The active video source is highlighted. The **Pause** control changes to **Resume** while the feed is paused.

## 🔎 Understanding the preview

| Preview indicator | Meaning |
| --- | --- |
| 🟩 Green box | Vehicle detection |
| 🟥 Red box with **VIOLATION** | A tracked crossing was counted while the red-signal toggle was on |
| 🟨 Yellow line | Stop line while the signal is not marked red |
| 🟥 Red line | Stop line while the signal is marked red |

## ⚠️ Limitations

- **Manual signal state:** The app does not detect traffic-light colors. The operator controls the red-signal toggle.
- **Simplified crossing rule:** It checks whether the center of the vehicle box crosses one horizontal line. It does not check direction of travel or whether the line matches a real road marking.
- **Approximate tracking:** Small, hidden, blurred, or closely spaced vehicles may be missed or confused. A temporary track is not proof of a unique vehicle.
- **CPU performance:** YOLOv3 can process video slowly on a CPU. Inference runs outside the UI thread so controls remain responsive, but detection itself may still be slow.
- **In-memory counts:** Counts reset when a new feed starts and are not saved to a report.
- **No plate recognition:** License-plate reading is not implemented.

Use clear, stable footage for testing. The results are experimental and are not proof of a real-world violation.

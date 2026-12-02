# Traffic Signal Violation Detection System

A Windows desktop prototype that analyzes traffic video, detects vehicles, and counts tracked vehicles crossing a configurable stop line while the operator marks the signal as red.

> **Prototype only:** The app does not recognize traffic-light colors or determine whether an actual legal violation occurred. Review every result manually; this is not an enforcement system.

## What it does

- Detects cars, motorbikes, buses, and trucks in a video or webcam feed.
- Tracks detected vehicles between frames.
- Draws a configurable horizontal stop line over the preview.
- Counts a vehicle crossing the line only while **Signal is red** is enabled.
- Shows a summary chart of counts by vehicle class.

The signal state is entered manually. The app does **not** read license plates, save a violation log, or automatically recognize traffic lights.

## Requirements

- Windows 10 or later
- Python 3.10 or 3.11
- A video file (`.mp4`, `.avi`, `.mov`, or `.mkv`) or a webcam
- YOLOv3 model files in the project's `models` folder:
  - `yolov3.cfg`
  - `yolov3.weights`
  - `coco.names`

The model files are third-party assets and are not included in the repository. Review their applicable licenses before use or redistribution. The large weights file is excluded from Git.

## Setup

Open PowerShell in the project folder (the folder containing this README). Create a virtual environment using Python 3.11:

```powershell
py -3.11 -m venv .venv
```

If you use Python 3.10, replace `3.11` with `3.10`. Then install the dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Download the YOLOv3 files

Run these commands from the project folder. The weights download is large and may take a few minutes:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe --fail --location --output "models\yolov3.cfg" "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"
curl.exe --fail --location --output "models\yolov3.weights" "https://pjreddie.com/media/files/yolov3.weights"
curl.exe --fail --location --output "models\coco.names" "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"
```

Alternatively, download the files from a trusted source and place them in `models` with the exact filenames shown above.

## Run the app

From the project folder:

```powershell
.\.venv\Scripts\python.exe -m tsvds
```

The app opens in its own desktop window; it is not a browser page or a VS Code tab.

## Controls

| Control | What it does |
| --- | --- |
| **Open video** | Choose a local traffic video. |
| **Use webcam** | Start the computer's default webcam. |
| **Stop-line height** | Move the horizontal line to the crossing point in the video. |
| **Signal is red** | Manually mark the signal red. Crossings are counted only while this is enabled. |
| **Pause / Resume** | Pause or continue the current video or webcam feed. |
| **Stop** | End the current feed. |
| **Show summary** | Open a chart of counted crossings by vehicle class. |

The active video source is highlighted. **Pause** changes to **Resume** while paused; **Stop** ends the feed rather than pausing it.

## Reading the preview

- **Green box:** a vehicle detection.
- **Red box with “VIOLATION”:** the tracked vehicle crossed the stop line while **Signal is red** was enabled. The red highlight marks the crossing frame.
- **Line color:** red when the signal toggle is enabled; yellow when it is off.

## Important limitations

- The signal toggle is manual; traffic-light recognition is not implemented.
- Crossing detection is based on the center of the vehicle's bounding box crossing one horizontal line. It does not check the vehicle's direction or whether the line matches a real road marking.
- Vehicle tracking can lose or confuse objects when they are small, hidden, blurred, or close together.
- YOLOv3 runs on the CPU and can process video slowly. Detection runs in the background so the controls remain responsive, but it does not make inference itself faster.
- Counts are kept in memory. They reset when a new feed is started and are not saved to a report.
- License-plate recognition is not implemented.

Use clear, stable footage with visible vehicles for testing. Do not treat the output as proof of a real-world violation.

## Tests

Run the test suite from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover vehicle tracking and app-control callbacks. They do not require model weights, a webcam, or a displayed app window.

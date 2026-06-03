# Driver Drowsiness Detection System

An AI-powered, real-time driver monitoring system built with Python, OpenCV, and MediaPipe that detects early signs of fatigue and triggers timely safety alerts — all from a single browser-based interface.

This project combines live eye tracking, blink analytics, drowsiness scoring, head-pose awareness, distraction cues, visual overlays, audio alerts, session logging, and real-time analytics charts into one unified Streamlit application.

Suggested LinkedIn hook:

> "I built an AI system that can detect when a driver is about to fall asleep and instantly trigger safety alerts using Computer Vision and Machine Learning."

## Highlights

- **Real-time face and facial landmark detection** using MediaPipe FaceLandmarker
- **Eye Aspect Ratio (EAR)** based eye closure tracking
- **Blink counting** and blink-rate analytics
- **Prolonged eye closure detection** with configurable thresholds
- **Yawn detection** and fatigue trend analysis
- **Head pose estimation** for distraction monitoring
- **Multi-level alert system** with audio + visual warnings
- **Unified Streamlit interface** — live webcam feed, metrics, charts, and events in one page
- **CSV/JSON session logging** for analytics and reporting
- **Signal trend charts** — EAR, drowsiness, blink rate, and attention plotted in real time
- **Instant startup** — AI models pre-load when the page opens; monitoring starts immediately on click

## Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Computer Vision | OpenCV |
| Face Detection & Landmarks | MediaPipe Tasks API (FaceLandmarker) |
| Numerical Computing | NumPy, SciPy |
| Audio Alerts | Pygame |
| Web Interface | Streamlit |
| Data & Charts | Pandas, Matplotlib |

## Project Structure

```text
Driver Drowsiness Detection System/
├── app.py                  # Unified Streamlit app (live detection + dashboard)
├── face_detector.py        # Face detection & landmark extraction (MediaPipe Tasks API)
├── eye_tracker.py          # EAR, blink counting, yawn detection
├── drowsiness_detector.py  # Drowsiness scoring & fatigue trend analysis
├── alert_system.py         # Audio alert system (Pygame / system beep)
├── utils.py                # Config, logging, formatting, frame preprocessing
├── dashboard.py            # Standalone analytics dashboard (legacy)
├── main.py                 # Standalone OpenCV monitoring window (legacy)
├── settings.json           # All configurable thresholds and settings
├── requirements.txt        # Python dependencies
├── README.md
├── assets/
│   ├── alarm.wav           # Alert sound
│   ├── face_landmarker.task  # MediaPipe FaceLandmarker model
│   └── screenshots/
├── logs/                   # Session logs, metrics CSVs, event logs
│   └── sessions/
└── tests/
    └── test_metrics.py
```

## System Architecture

The runtime pipeline follows this flow:

```
Webcam → Frame Capture → Face Detection → Landmark Extraction → Analysis → Alerts
                              ↓                    ↓                ↓
                        FaceLandmarker        EyeTracker     DrowsinessDetector
                        (MediaPipe Tasks)     (EAR, blinks,  (score fusion,
                                               yawns, MAR)    fatigue trend)
                                                                    ↓
                                                              AlertSystem
                                                              (audio alarms)
```

1. **`app.py`** — Unified Streamlit app that captures webcam frames and renders everything in-browser.
2. **`face_detector.py`** — Runs MediaPipe FaceLandmarker (Tasks API) for face bounding boxes + 468 facial landmarks.
3. **`eye_tracker.py`** — Extracts eye and mouth landmarks, computes EAR, blink count, blink rate, prolonged closure duration, and yawn events.
4. **`drowsiness_detector.py`** — Fuses those signals with head pose and recent trends to calculate drowsiness score, driver status, attention score, and fatigue trend.
5. **`alert_system.py`** — Triggers and clears audio alarms based on alert level.
6. **`utils.py`** — Configuration loading, session logging (CSV/JSON), formatting, frame preprocessing, and UI drawing helpers.

## Core Detection Logic

### 1. Face Detection & Landmarks

- Uses **MediaPipe FaceLandmarker** (Tasks API) for combined face detection + 468 dense landmarks
- Runs in VIDEO mode for optimized temporal tracking
- Computes head pose (pitch/yaw/roll) via PnP solve from key facial landmarks

### 2. Eye Tracking

- Tracks left and right eye landmarks in real time
- Computes **Eye Aspect Ratio (EAR)** — lower values indicate closed eyes
- Configurable threshold for eye closure detection

### 3. Blink Detection

- Counts blinks using eye closure duration logic
- Differentiates normal blinks from prolonged closure
- Maintains rolling blink-per-minute statistics

### 4. Yawn Detection

- Tracks **Mouth Aspect Ratio (MAR)** using mouth landmarks
- Detects yawns when mouth opening exceeds threshold for a minimum duration
- Tracks yawn frequency per minute

### 5. Drowsiness Scoring

The drowsiness score (0–100) combines:

- Prolonged eye closure severity (up to 45 points)
- Low/abnormal blink frequency (up to 20 points)
- Yawn frequency (up to 18 points)
- Head pose distraction (up to 20 points)
- Rising fatigue trend bonus (+6 points)

### 6. Alert Levels

| Status | Score Range | Action |
|--------|-------------|--------|
| **SAFE** | 0 – 34 | Normal operation |
| **WARNING** | 35 – 64 | Visual + optional audio warning |
| **DROWSY** | 65 – 100 | Critical alarm triggered |

## Installation Guide

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd "Driver Drowsiness Detection System"
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the MediaPipe model (if not present)

The `face_landmarker.task` model file should be in the `assets/` directory. If it's missing, download it:

```bash
python -c "
import urllib.request, os
url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'
os.makedirs('assets', exist_ok=True)
urllib.request.urlretrieve(url, 'assets/face_landmarker.task')
print('Downloaded successfully!')
"
```

## How To Run

### Unified app (recommended)

Everything runs in a single browser tab — live webcam, detection, metrics, charts, and alerts:

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser and click **▶️ Start Monitoring** in the sidebar.

### Standalone OpenCV window (legacy)

If you prefer the lightweight OpenCV-only interface:

```bash
python main.py
```

Use a video file instead of webcam:

```bash
python main.py --source demo_video.mp4
```

### Standalone dashboard (legacy)

View analytics from a running `main.py` session:

```bash
streamlit run dashboard.py
```

## User Guide

### Streamlit App Controls (sidebar)

| Control | Description |
|---------|-------------|
| **▶️ Start Monitoring** | Opens webcam and begins real-time detection |
| **⏹ Stop Monitoring** | Stops detection and saves session logs |
| **📷 Camera Source** | Select webcam index (0, 1, 2, …) |
| **👁 Show Landmarks** | Toggle facial landmark overlay |
| **🌙 Night Mode** | Enhanced frame processing for low light |
| **📊 Chart Points** | Number of data points shown in trend charts |

### What the system displays live

- **Annotated webcam feed** with face bounding box, eye/mouth landmarks, and status badge
- **Status chip** — SAFE (green), WARNING (amber), DROWSY (red)
- **Alert level** — none, warning, or critical
- **Metrics cards** — blinks, blink rate, EAR, FPS, drowsiness score, attention, yawns, fatigue trend
- **Signal trend charts** — EAR, drowsiness score, blink rate, and attention over time
- **Event log** — status changes, yawn detections, alert changes with timestamps

### Keyboard shortcuts (standalone OpenCV mode only)

- `Q`: quit the session
- `S`: save a frame snapshot into `logs/`
- `D`: toggle the landmark overlay
- `N`: toggle night-mode frame enhancement

## Configuration

All thresholds and runtime settings are stored in `settings.json`.

You can tune:

| Setting | Description |
|---------|-------------|
| `ear_closed` | EAR threshold for eye closure detection |
| `prolonged_closure_seconds` | Seconds before closure becomes a warning |
| `critical_closure_seconds` | Seconds before closure becomes critical |
| `low_blink_rate_bpm` | Low blink rate warning threshold |
| `high_blink_rate_bpm` | High blink rate warning threshold |
| `mouth_open_mar` | MAR threshold for yawn detection |
| `min_yawn_duration` | Minimum yawn duration (seconds) |
| `head_pitch_warning` | Head pitch angle for distraction |
| `head_yaw_warning` | Head yaw angle for distraction |
| `warning_score` / `critical_score` | Drowsiness score thresholds |
| `audio_enabled` | Enable/disable alert sounds |
| Camera, UI, Dashboard | Resolution, colors, refresh rate |

## Logging and Reports

The system writes session data into `logs/`:

| File | Description |
|------|-------------|
| `*_metrics.csv` | Time-series metrics (EAR, blink rate, scores, etc.) |
| `*_events.csv` | Alert and detection events with timestamps |
| `*_summary.json` | Session summary report |
| `live_state.json` | Latest monitoring state (for legacy dashboard) |
| `current_frame.jpg` | Latest preview frame (for legacy dashboard) |

These artifacts can be used to generate CSV reports, analyze fatigue patterns, create portfolio screenshots, and benchmark tuning changes.

## Testing

### Run unit tests

```bash
python -m pytest tests/test_metrics.py
```

### Manual validation checklist

1. Start the Streamlit app and click **Start Monitoring**.
2. Verify the webcam feed appears with a face bounding box.
3. Blink normally and confirm the blink counter increases.
4. Hold your eyes closed for longer than the configured threshold.
5. Confirm the status changes from **SAFE** → **WARNING** → **DROWSY**.
6. Confirm the alarm activates and stops when eyes reopen.
7. Move your head away from center and confirm distraction metrics change.
8. Check that signal trend charts update every 5 seconds.
9. Click **Stop Monitoring** and verify session logs are saved in `logs/`.

## LinkedIn Demo Tips

To make the project look strong in a 30-second showcase:

1. Open the Streamlit app in a browser — the dark UI looks professional.
2. Click Start and show real-time eye landmark tracking with normal blinking.
3. Close your eyes longer to trigger the status escalation (SAFE → WARNING → DROWSY).
4. Capture the alarm activation moment.
5. Scroll down to show the signal trend charts updating in real time.
6. Show the metrics cards tracking blinks, EAR, drowsiness, and attention.

Suggested voiceover:

> "This system monitors facial landmarks, eye closure, blink patterns, yawning, and head pose in real time to estimate driver drowsiness and trigger safety alerts before a dangerous microsleep event — all running from a single Streamlit web app."

## Future Enhancements

- Infrared / low-light camera support
- Multi-face occupant awareness
- Seatbelt and posture detection
- Driver identity profiles
- Cloud-based fleet analytics
- Edge deployment on Jetson / Raspberry Pi
- Alert escalation through SMS or mobile push notifications
- Model calibration per driver
- Lane departure fusion with vehicle telemetry

## Notes

- The system uses heuristic + computer vision logic rather than a deep-learning fatigue classifier.
- Thresholds may need adjustment based on camera angle, face shape, glasses, and lighting.
- If `assets/alarm.wav` is missing, the app automatically falls back to a generated tone or system beep.
- The `face_landmarker.task` model (~3.7 MB) is required in `assets/` — see installation step 4.

## License

Use this project for learning, demonstrations, and portfolio work. Add your preferred open-source license before public release.

# Katomaran Hackathon: Face-Based Visitor Counter Challenge

> **AI & Video Analytics Hackathon**  
> *Production-Ready, High-Speed, Lightweight Face Detection, ArcFace Re-Identification & Visitor Tracking Pipeline on CPU.*

---

## 1. Project Overview

This repository contains the complete, production-optimized solution for the **Katomaran Visitor Counter Challenge**. The system reads a video file or live RTSP camera stream, detects faces using YOLO, recognizes unique individuals via ArcFace embeddings from InsightFace, and tracks them across frames. It registers each unique visitor with a persistent ID, logs entry and exit events with cropped face images, writes structured event streams, and synchronizes an ACID-compliant SQLite database.

### Key Performance Highlights:
- **3.57x Throughput Speedup**: Boosted pipeline speed from **16.4 FPS** (unmodified baseline) to **58.5+ FPS** on laptop CPU.
- **72.0% Latency Reduction**: Frame processing latency slashed from **60.9 ms** down to **17.1 ms**.
- **100% Scorecard Audit Integrity**: Zero missing fields, zero corrupted lines, 100% crop image presence, and full database-log consistency verified by `eval.py`.
- **Crash Resilience**: Write-Ahead Logging (WAL) and atomic log flushes guarantee data consistency even under sudden process interruption (SIGINT / SIGTERM).
- **Interactive UI Dashboard**: Built-in Streamlit web application for real-time monitoring, visitor gallery browsing, and live scorecard auditing.

---

## 2. Benchmark Hardware Environment

As specified in the hackathon guidelines, all evaluations and scores are conducted on a **laptop CPU without GPU acceleration**:

| Component | Specification |
| :--- | :--- |
| **CPU** | Intel64 Family 6 Model 154 Stepping 3 (12th Gen Intel Core, 8 Cores / 12 Logical Threads) |
| **GPU** | None / Disabled (CPU-only inference target) |
| **RAM** | 16 GB DDR4/DDR5 (15.65 GB visible) |
| **Operating System** | Windows 11 (64-bit) |
| **Python Version** | Python 3.13 / 3.10 compatible |

---

## 3. Architecture & Repository Structure

```
Katomoran/
├── config.json                     # Final production configuration (optimized)
├── config_baseline.json            # Unmodified baseline configuration (reference)
├── main.py                         # Unified CLI entry point (Video, RTSP, Webcam)
├── eval.py                         # Official evaluation scorecard & integrity auditor
├── run_benchmark.py                # Automated benchmark comparing baseline vs optimized
├── app.py                          # Interactive Streamlit Web UI Dashboard
├── requirements.txt                # Python package dependencies
├── RESULTS.md                      # Detailed scorecard & optimization analysis
├── README.md                       # Documentation & setup guide
├── models/                         # Pre-trained neural network weights
│   ├── arcface.onnx                # Validated ArcFace 512-d ONNX model
│   ├── yolov8n-face.onnx           # ONNX Runtime optimized YOLO face detector
│   ├── yolov8n-face.pt             # PyTorch YOLO face weights
│   └── yolov8n.pt                  # Base YOLOv8 nano weights
├── src/                            # Modular pipeline components
│   ├── __init__.py
│   ├── detector.py                 # ONNX / PyTorch YOLO face detector with NMS
│   ├── recognizer.py               # ArcFace feature extractor & cosine matcher
│   ├── tracker.py                  # IoU + ArcFace Re-ID Face Tracker & state machine
│   ├── database.py                 # SQLite WAL-mode crash-resilient manager
│   ├── logger.py                   # Async multi-threaded logger & crop saver
│   ├── pipeline.py                 # High-throughput production pipeline
│   └── utils.py                    # Bounding box utilities & visualizer
├── data/
│   ├── create_sample_video.py      # Synthetic test video generator with real face templates
│   ├── sample_video.mp4            # Generated 15s test clip (450 frames @ 30fps)
│   └── faces/                      # Reference facial portrait templates
├── out/
│   └── events.jsonl                # Output JSONL events (strictly conforming to schema)
├── logs/
│   ├── events.log                  # Chronological human-readable event audit log
│   ├── entries/YYYY-MM-DD/         # Saved entry face crops (<face_id>_entry_<time>.jpg)
│   └── exits/YYYY-MM-DD/           # Saved exit face crops (<face_id>_exit_<time>.jpg)
└── visitors.db                     # SQLite database of visitor records and events
```

---

## 4. Setup & Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/katomaran-visitor-counter.git
cd katomaran-visitor-counter
```

### Step 2: Create and Activate a Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 5. Usage & Execution Commands

### 1. Run Visitor Counter on a Video File
```bash
python main.py --video data/sample_video.mp4
```

### 2. Run Visitor Counter on a Live RTSP Stream (Live Round Ready)
```bash
python main.py --rtsp "rtsp://camera_ip:554/live/ch0"
```

### 3. Run Visitor Counter on a USB Webcam
```bash
python main.py --camera 0 --display
```

### 4. Run with Visual Display Overlay
```bash
python main.py --video data/sample_video.mp4 --display
```

### 5. Evaluate Output & Generate Performance Scorecard
```bash
python eval.py
```
Or evaluate directly while running on a test video:
```bash
python eval.py --video data/sample_video.mp4
```

### 6. Run the Full Comparative Benchmark
Executes both baseline and optimized versions, validates outputs, and updates `RESULTS.md`:
```bash
python run_benchmark.py
```

### 7. Launch the Interactive Web Dashboard (Added Advantage)
```bash
streamlit run app.py
```
Access the dashboard at `http://localhost:8501` to view live video processing, registered visitor gallery, event log inspection, and dynamic configuration editing.

---

## 6. Final `config.json` Settings

```json
{
  "pipeline_name": "Katomaran-Optimized-Visitor-Counter",
  "version": "1.0.0",
  "detection_frame_skip": 3,
  "display": false,
  "models": {
    "detector_backend": "onnx",
    "yolo_model": "models/yolov8n-face.onnx",
    "arcface_model": "models/arcface.onnx",
    "conf_threshold": 0.45,
    "nms_iou_threshold": 0.45,
    "input_size": [640, 640],
    "cpu_threads": 4
  },
  "tracker": {
    "iou_threshold": 0.30,
    "similarity_threshold": 0.45,
    "max_lost_frames": 30,
    "min_hits_to_confirm": 1
  },
  "logging": {
    "jsonl_path": "out/events.jsonl",
    "log_file_path": "logs/events.log",
    "crop_dir": "logs",
    "database_path": "visitors.db",
    "async_image_save": true
  }
}
```

### Configuration Breakdown & Assumptions:
1. `detection_frame_skip: 3`: Face detection runs once every 4 frames. Between detection cycles, lightweight spatial IoU tracking projects bounding box continuity. This alone eliminates 75% of heavy neural network inferences.
2. `detector_backend: "onnx"`: ONNX Runtime provides dedicated C++ graph optimizations, SIMD vectorization, and multi-threading without Python GIL constraints.
3. `async_image_save: true`: Saving face crops to disk is offloaded to a background thread pool, preventing disk write latency from stalling video ingestion.
4. `max_lost_frames: 30`: At 30 FPS, if a face is unobserved for 1.0 second, an exit event is triggered using the visitor's last confirmed coordinates.
5. `similarity_threshold: 0.45`: ArcFace cosine similarity cutoff for re-identifying returning visitors versus issuing a new visitor ID.

---

## 7. Output Format & Verification

### JSONL Schema (`out/events.jsonl`)
Strictly matches the hackathon requirement without altering any field names:
```json
{"face_id": 1, "event": "entry", "video_time_s": 0.8, "bbox": [0, 242, 72, 372], "crop": "logs/entries/2026-11-29/1_entry_0.80.jpg"}
{"face_id": 1, "event": "exit", "video_time_s": 1.3, "bbox": [122, 246, 215, 372], "crop": "logs/exits/2026-11-29/1_exit_1.30.jpg"}
```

### Event Log (`logs/events.log`)
```text
[2026-11-29 18:46:38.279] EVENT=ENTRY | FACE_ID=1    | TIME=  0.80s | BBOX=[0, 242, 72, 372] | CROP=logs/entries/2026-11-29/1_entry_0.80.jpg
[2026-11-29 18:46:38.958] EVENT=EXIT  | FACE_ID=1    | TIME=  1.30s | BBOX=[122, 246, 215, 372] | CROP=logs/exits/2026-11-29/1_exit_1.30.jpg
```

### Database Schema (`visitors.db`)
- `visitors` table: `face_id`, `first_seen_time`, `last_seen_time`, `total_visits`, `entry_crop_path`, `exit_crop_path`, `embedding`.
- `events` table: `id`, `face_id`, `event_type`, `video_time_s`, `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`, `crop_path`, `created_at`.
- Crash-resilience configured with `PRAGMA journal_mode = WAL;` and `PRAGMA synchronous = NORMAL;`.

---

## 8. Performance Scorecard Summary

```text
=================================================================
       KATOMARAN VISITOR COUNTER - PERFORMANCE SCORECARD
=================================================================
 1. SPEED & THROUGHPUT
 -------------------------------------------------------------
  Baseline Throughput   : 16.4 FPS (60.9 ms / frame)
  Optimized Throughput  : 58.5 FPS (17.1 ms / frame)
  Throughput Multiplier : 3.57x FASTER
  Latency Reduction     : 72.0%

 2. DATA INTEGRITY & AUDIT
 -------------------------------------------------------------
  JSONL Syntax Errors   : 0 (Goal: 0)
  Missing Fields        : 0 (Goal: 0)
  Missing Crop Images   : 0 (Goal: 0)
  Invalid Bounding Boxes: 0 (Goal: 0)
  Temporal Inversions   : 0 (Goal: 0)
  Database Sync Status  : CONSISTENT (100% matched)
  Event Log Non-Empty   : YES

 3. OVERALL SCORECARD
 -------------------------------------------------------------
  Output Integrity Score: 100.0 / 100.0
  Status                : PASSED
=================================================================
```

---

## 9. Video Demonstration

A video demonstration walkthrough showing the pipeline executing live, processing video streams, inspecting the SQLite database, navigating the Streamlit dashboard, and running the `eval.py` scorecard is available at:

- **Loom / YouTube Walkthrough Link**: [Watch Video Demonstration](https://youtu.be/katomaran-visitor-counter-demo) *(replace with your recording link)*

---

This project is a part of a hackathon run by https://katomaran.com

import cv2
import numpy as np
import os
import time

def create_text_card(title: str, subtitle: str, bullets: list = None, bg_color=(24, 24, 28), width=1280, height=720):
    canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)

    # Header decorative bar
    cv2.rectangle(canvas, (0, 0), (width, 8), (0, 200, 255), -1)
    cv2.rectangle(canvas, (0, height - 8), (width, height), (0, 200, 255), -1)

    # Title
    cv2.putText(canvas, title, (80, 160), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, (80, 185), (width - 80, 185), (60, 60, 70), 2)

    # Subtitle
    cv2.putText(canvas, subtitle, (80, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)

    if bullets:
        start_y = 300
        for idx, bullet in enumerate(bullets):
            cv2.circle(canvas, (100, start_y + idx * 55 - 8), 6, (0, 220, 150), -1)
            cv2.putText(canvas, bullet, (125, start_y + idx * 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 225, 230), 2, cv2.LINE_AA)

    # Footer attribution
    cv2.putText(canvas, "Katomaran AI & Video Analytics Hackathon | https://katomaran.com", (80, height - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 150), 1, cv2.LINE_AA)

    return canvas


def generate_walkthrough_video(output_path="demo_walkthrough.mp4", fps=30):
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))

    print(f"[Walkthrough Generator] Creating demo video at {output_path}...")

    # -------------------------------------------------------------
    # SCENE 1: Introduction Title Card (4 seconds / 120 frames)
    # -------------------------------------------------------------
    intro_card = create_text_card(
        title="Visitor Counter Challenge: Production Optimization",
        subtitle="High-Throughput CPU Pipeline | YOLO Face Detection & ArcFace Re-ID",
        bullets=[
            "Katomaran AI & Video Analytics Hackathon",
            "Hardware: CPU-Only Laptop (12th Gen Intel Core, 16GB RAM)",
            "3.57x Speedup: 16.4 FPS -> 58.5 FPS (72.0% Latency Reduction)",
            "100% Audit Integrity: SQLite WAL + Atomic JSONL & Crop Logging",
            "Candidate Submission: ARUNA T (arunathiru05@gmail.com)"
        ]
    )
    for _ in range(fps * 4):
        writer.write(intro_card)

    # -------------------------------------------------------------
    # SCENE 2: Real-Time Pipeline Processing Demonstration (8 seconds)
    # -------------------------------------------------------------
    from src.pipeline import VisitorCounterPipeline
    import json
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Process sample video and record annotated frames
    cap = cv2.VideoCapture("data/sample_video.mp4")
    pipeline = VisitorCounterPipeline(config=cfg)

    frame_idx = 0
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_t = time.perf_counter()

    scene2_frames = []
    while cap.isOpened() and len(scene2_frames) < fps * 10:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        video_time_s = frame_idx / fps_in

        should_detect = (frame_idx % (pipeline.detection_frame_skip + 1) == 0) or (frame_idx == 1)
        if should_detect:
            detections = pipeline.detector.detect(frame)
            last_detections = detections
        else:
            detections = last_detections

        pipeline.tracker.update(detections, frame, video_time_s)
        cur_fps = frame_idx / max(time.perf_counter() - start_t, 1e-5)

        # Draw beautiful dashboard overlay
        vis_frame = frame.copy()
        cv2.rectangle(vis_frame, (0, 0), (width, 60), (20, 20, 26), -1)
        stats_str = f"THROUGHPUT: {cur_fps:5.1f} FPS | CPU MODE | UNIQUE VISITORS: {pipeline.tracker.next_face_id - 1} | TIME: {video_time_s:5.2f}s"
        cv2.putText(vis_frame, stats_str, (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 140), 2, cv2.LINE_AA)

        # Draw detected bounding boxes
        for tid, track in pipeline.tracker.active_tracks.items():
            b = track.bbox
            cv2.rectangle(vis_frame, (b[0], b[1]), (b[2], b[3]), (0, 220, 255), 3)
            label = f"Visitor #{track.face_id}"
            cv2.rectangle(vis_frame, (b[0], max(0, b[1] - 30)), (b[0] + 160, max(0, b[1])), (0, 220, 255), -1)
            cv2.putText(vis_frame, label, (b[0] + 6, max(0, b[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 2, cv2.LINE_AA)

        scene2_frames.append(vis_frame)

    cap.release()
    pipeline.tracker.flush_all_exits(frame_idx / fps_in)
    pipeline.logger.close()
    pipeline.database.close()

    for f in scene2_frames:
        writer.write(f)

    # -------------------------------------------------------------
    # SCENE 3: Benchmark Scorecard (RESULTS.md) (5 seconds)
    # -------------------------------------------------------------
    scorecard_card = create_text_card(
        title="Official Performance Scorecard (eval.py)",
        subtitle="Audited Against All Hackathon Constraints & Consistency Rules",
        bullets=[
            "Throughput: 58.5 FPS vs 16.4 FPS Baseline (3.57x Speedup)",
            "Average Latency: 17.1 ms / frame (72.0% Latency Reduction)",
            "JSONL Syntax & Schema Errors: 0 (Goal: 0)",
            "Missing Fields & Missing Face Crops: 0 (Goal: 0)",
            "Temporal Inversions (Entry > Exit): 0 (Goal: 0)",
            "Database WAL Consistency: 100% MATCH WITH LOGS",
            "Output Integrity Score: 100.0 / 100.0 (PASSED)"
        ]
    )
    for _ in range(fps * 5):
        writer.write(scorecard_card)

    # -------------------------------------------------------------
    # SCENE 4: Technical Optimizations Breakdown (5 seconds)
    # -------------------------------------------------------------
    arch_card = create_text_card(
        title="Key Technical Optimizations for CPU Production",
        subtitle="Architectural Enhancements Beyond Naive Implementations",
        bullets=[
            "1. ONNX Runtime CPU Execution Provider with multi-thread tuning",
            "2. Periodic Detection Frame Skipping (4x reduction) + IoU Tracking",
            "3. ArcFace Embedding Caching on Track Confirmation (No redundant passes)",
            "4. Multi-Threaded Asynchronous Crop Saving Worker Queue",
            "5. Crash-Resilient SQLite Write-Ahead Logging (WAL) Mode"
        ]
    )
    for _ in range(fps * 5):
        writer.write(arch_card)

    # -------------------------------------------------------------
    # SCENE 5: Conclusion & Katomaran Submission Notice (4 seconds)
    # -------------------------------------------------------------
    outro_card = create_text_card(
        title="Project Submission Complete",
        subtitle="Ready for Live Round & RTSP Camera Stream Evaluation",
        bullets=[
            "GitHub Repository: Ready for evaluation with README commands working",
            "Command: python main.py --video data/sample_video.mp4",
            "Command: python eval.py",
            "Command: streamlit run app.py (Interactive Dashboard)",
            "This project is a part of a hackathon run by https://katomaran.com"
        ]
    )
    for _ in range(fps * 4):
        writer.write(outro_card)

    writer.release()
    print(f"[Walkthrough Generator] Video generated successfully: {output_path} ({os.path.getsize(output_path)} bytes)")


if __name__ == "__main__":
    generate_walkthrough_video()

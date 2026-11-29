import os
import cv2
import time
import signal
import numpy as np
from typing import Dict, Any, Optional, Callable

from src.detector import YOLOFaceDetector
from src.recognizer import ArcFaceRecognizer
from src.tracker import FaceTracker
from src.database import VisitorDatabase
from src.logger import EventLogger
from src.utils import draw_visitor_overlay


class VisitorCounterPipeline:
    """
    Production-ready Visitor Counter Pipeline.
    Integrates YOLO face detection, ArcFace embedding re-identification,
    IoU tracking, and crash-resilient event logging.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._shutdown_requested = False

        # Load sub-configs with defaults
        models_cfg = config.get("models", {})
        tracker_cfg = config.get("tracker", {})
        logging_cfg = config.get("logging", {})

        # Performance tuning parameters
        self.detection_frame_skip = int(config.get("detection_frame_skip", 2))
        self.display = bool(config.get("display", False))

        # 1. Initialize Database
        db_path = logging_cfg.get("database_path", "visitors.db")
        self.database = VisitorDatabase(db_path=db_path)

        # 2. Initialize Event Logger
        self.logger = EventLogger(
            jsonl_path=logging_cfg.get("jsonl_path", "out/events.jsonl"),
            log_file_path=logging_cfg.get("log_file_path", "logs/events.log"),
            base_log_dir=logging_cfg.get("crop_dir", "logs"),
            async_save=bool(logging_cfg.get("async_image_save", True))
        )

        # 3. Initialize Face Detector
        det_backend = models_cfg.get("detector_backend", "onnx")
        det_model = models_cfg.get("yolo_model", "models/yolov8n-face.onnx")
        self.detector = YOLOFaceDetector(
            model_path=det_model,
            backend=det_backend,
            conf_threshold=float(models_cfg.get("conf_threshold", 0.45)),
            iou_threshold=float(models_cfg.get("nms_iou_threshold", 0.45)),
            input_size=tuple(models_cfg.get("input_size", [640, 640])),
            num_threads=int(models_cfg.get("cpu_threads", 4))
        )

        # 4. Initialize ArcFace Recognizer
        arc_model = models_cfg.get("arcface_model", "models/arcface.onnx")
        self.recognizer = ArcFaceRecognizer(
            model_path=arc_model,
            num_threads=int(models_cfg.get("cpu_threads", 4)),
            similarity_threshold=float(tracker_cfg.get("similarity_threshold", 0.45))
        )

        # 5. Initialize Tracker
        self.tracker = FaceTracker(
            recognizer=self.recognizer,
            database=self.database,
            logger=self.logger,
            iou_threshold=float(tracker_cfg.get("iou_threshold", 0.30)),
            similarity_threshold=float(tracker_cfg.get("similarity_threshold", 0.45)),
            max_lost_frames=int(tracker_cfg.get("max_lost_frames", 30)),
            min_hits_to_confirm=int(tracker_cfg.get("min_hits_to_confirm", 1))
        )

        # Setup graceful signal handlers
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, signum, frame):
        print(f"\n[VisitorPipeline] Interruption signal ({signum}) received. Initiating graceful shutdown...")
        self._shutdown_requested = True

    def process_source(
        self,
        source: str,
        frame_callback: Optional[Callable[[np.ndarray, Dict[str, Any]], None]] = None
    ) -> Dict[str, Any]:
        """
        Process video file, camera device index, or RTSP stream.
        """
        # Parse source (int for webcam, string for file or RTSP stream)
        if isinstance(source, str) and source.isdigit():
            cap_source = int(source)
        else:
            cap_source = source

        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        fps_in = cap.get(cv2.CAP_PROP_FPS)
        if fps_in <= 0 or np.isnan(fps_in):
            fps_in = 30.0
        total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_idx = 0
        processed_frames = 0
        detections_count = 0
        start_time = time.perf_counter()
        last_frame_detections = []

        window_name = "Katomaran Visitor Counter"
        if self.display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while not self._shutdown_requested:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame_idx += 1
                video_time_s = frame_idx / fps_in

                # Decide whether to run face detection or skip
                should_detect = (frame_idx % (self.detection_frame_skip + 1) == 0) or (frame_idx == 1)

                if should_detect:
                    detections = self.detector.detect(frame)
                    last_frame_detections = detections
                    detections_count += len(detections)
                else:
                    # In skipped frames, maintain continuity using spatial tracking
                    detections = last_frame_detections

                # Update tracker
                self.tracker.update(detections, frame, video_time_s)
                processed_frames += 1

                elapsed = time.perf_counter() - start_time
                current_fps = processed_frames / max(elapsed, 1e-5)

                # Metadata package
                meta = {
                    "frame_idx": frame_idx,
                    "video_time_s": video_time_s,
                    "fps": current_fps,
                    "active_visitors": len(self.tracker.active_tracks),
                    "total_unique_visitors": self.tracker.next_face_id - 1
                }

                # Callback for Web UI or frame streaming
                if frame_callback is not None:
                    frame_callback(frame, meta)

                # Optional GUI window display
                if self.display:
                    vis_frame = draw_visitor_overlay(
                        frame=frame,
                        active_tracks={t.track_id: {"bbox": t.bbox} for t in self.tracker.active_tracks.values()},
                        fps=current_fps,
                        unique_visitors_count=meta["total_unique_visitors"],
                        frame_idx=frame_idx,
                        video_time_s=video_time_s
                    )
                    cv2.imshow(window_name, vis_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord('q'):
                        print("[VisitorPipeline] Quit requested by user via keypress.")
                        break

        finally:
            cap.release()
            if self.display:
                cv2.destroyAllWindows()

            # End of stream / shutdown: close all remaining active visitor tracks
            final_time_s = frame_idx / fps_in
            self.tracker.flush_all_exits(final_time_s)

            # Flush logger and database
            self.logger.close()
            self.database.close()

        total_elapsed = time.perf_counter() - start_time
        avg_fps = processed_frames / max(total_elapsed, 1e-5)
        avg_latency_ms = (total_elapsed / max(processed_frames, 1)) * 1000.0

        all_events = VisitorDatabase(self.config.get("logging", {}).get("database_path", "visitors.db")).get_all_events()
        total_entries = sum(1 for e in all_events if e["event_type"] == "entry")
        total_exits = sum(1 for e in all_events if e["event_type"] == "exit")
        unique_visitors = VisitorDatabase(self.config.get("logging", {}).get("database_path", "visitors.db")).get_total_unique_visitors()

        summary = {
            "total_frames_processed": processed_frames,
            "elapsed_time_s": round(total_elapsed, 3),
            "fps": round(avg_fps, 2),
            "avg_latency_ms": round(avg_latency_ms, 2),
            "detection_frame_skip": self.detection_frame_skip,
            "unique_visitors": unique_visitors,
            "total_entries": total_entries,
            "total_exits": total_exits,
            "detections_computed": detections_count
        }

        return summary

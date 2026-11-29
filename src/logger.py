import os
import json
import cv2
import queue
import threading
from datetime import datetime
from typing import List, Dict, Any, Optional
import numpy as np


class EventLogger:
    """
    Thread-safe, crash-resilient Event Logger.
    Manages:
      1. out/events.jsonl (Strict hackathon schema required by eval.py)
      2. logs/events.log (Human readable timestamped event log)
      3. logs/entries/YYYY-MM-DD/<face_id>_entry_<time>.jpg
      4. logs/exits/YYYY-MM-DD/<face_id>_exit_<time>.jpg
    Uses an asynchronous image writer queue to eliminate disk I/O stalls from the video processing pipeline.
    """

    def __init__(
        self,
        jsonl_path: str = "out/events.jsonl",
        log_file_path: str = "logs/events.log",
        base_log_dir: str = "logs",
        async_save: bool = True
    ):
        self.jsonl_path = jsonl_path
        self.log_file_path = log_file_path
        self.base_log_dir = base_log_dir
        self.async_save = async_save

        # Ensure directories exist
        os.makedirs(os.path.dirname(self.jsonl_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)

        self.date_str = datetime.now().strftime("%Y-%m-%d")
        self.entries_dir = os.path.join(self.base_log_dir, "entries", self.date_str)
        self.exits_dir = os.path.join(self.base_log_dir, "exits", self.date_str)
        os.makedirs(self.entries_dir, exist_ok=True)
        os.makedirs(self.exits_dir, exist_ok=True)

        self._file_lock = threading.Lock()

        # Open files in append mode with immediate flushing
        self.jsonl_file = open(self.jsonl_path, "a", encoding="utf-8")
        self.log_file = open(self.log_file_path, "a", encoding="utf-8")

        # Async image saving queue
        self._image_queue = queue.Queue(maxsize=1000)
        self._shutdown_event = threading.Event()
        self._worker_thread = None

        if self.async_save:
            self._worker_thread = threading.Thread(target=self._image_writer_worker, daemon=True)
            self._worker_thread.start()

    def _image_writer_worker(self):
        while not self._shutdown_event.is_set() or not self._image_queue.empty():
            try:
                task = self._image_queue.get(timeout=0.1)
                save_path, crop_img = task
                if crop_img is not None and crop_img.size > 0:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    cv2.imwrite(save_path, crop_img)
                self._image_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[EventLogger Warning] Failed to save crop: {e}")

    def generate_crop_path(self, face_id: int, event_type: str, video_time_s: float) -> str:
        """
        Generates crop path conforming to:
        logs/entries/YYYY-MM-DD/<face_id>_entry_<time_formatted>.jpg
        """
        folder = "entries" if event_type.lower() == "entry" else "exits"
        time_str = f"{video_time_s:.2f}"
        filename = f"{face_id}_{event_type.lower()}_{time_str}.jpg"
        # Relative path using forward slashes as expected by eval.py
        rel_path = f"logs/{folder}/{self.date_str}/{filename}"
        return rel_path

    def log_event(
        self,
        face_id: int,
        event_type: str,
        video_time_s: float,
        bbox: List[int],
        face_crop: Optional[np.ndarray] = None
    ) -> str:
        """
        Record an event:
          - Write strictly formatted record to out/events.jsonl
          - Write line to logs/events.log
          - Save cropped face image to logs/entries/ or logs/exits/
        Returns: crop relative path
        """
        video_time_s = round(float(video_time_s), 2)
        crop_rel_path = self.generate_crop_path(face_id, event_type, video_time_s)

        # 1. Save crop image
        if face_crop is not None and face_crop.size > 0:
            if self.async_save:
                try:
                    self._image_queue.put_nowait((crop_rel_path, face_crop.copy()))
                except queue.Full:
                    # Fallback synchronous write if queue fills
                    cv2.imwrite(crop_rel_path, face_crop)
            else:
                cv2.imwrite(crop_rel_path, face_crop)

        # 2. Prepare JSONL record
        # Format: {"face_id": 7, "event": "entry", "video_time_s": 12.48, "bbox": [412, 188, 498, 290], "crop": "logs/entries/2026-12-01/7_entry_12.48.jpg"}
        record = {
            "face_id": int(face_id),
            "event": str(event_type).lower(),
            "video_time_s": video_time_s,
            "bbox": [int(b) for b in bbox],
            "crop": crop_rel_path
        }
        json_line = json.dumps(record)

        # 3. Prepare Human-readable Log line
        log_line = (
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] "
            f"EVENT={event_type.upper():<5} | FACE_ID={face_id:<4} | "
            f"TIME={video_time_s:6.2f}s | BBOX={bbox} | CROP={crop_rel_path}\n"
        )

        # 4. Atomic write and flush
        with self._file_lock:
            self.jsonl_file.write(json_line + "\n")
            self.jsonl_file.flush()
            os.fsync(self.jsonl_file.fileno())

            self.log_file.write(log_line)
            self.log_file.flush()
            os.fsync(self.log_file.fileno())

        return crop_rel_path

    def flush(self):
        with self._file_lock:
            if not self.jsonl_file.closed:
                self.jsonl_file.flush()
                try:
                    os.fsync(self.jsonl_file.fileno())
                except Exception:
                    pass
            if not self.log_file.closed:
                self.log_file.flush()
                try:
                    os.fsync(self.log_file.fileno())
                except Exception:
                    pass

    def close(self):
        # Wait for queue to drain
        if self.async_save and self._worker_thread:
            self._shutdown_event.set()
            try:
                self._worker_thread.join(timeout=3.0)
            except Exception:
                pass

        self.flush()

        with self._file_lock:
            if not self.jsonl_file.closed:
                self.jsonl_file.close()
            if not self.log_file.closed:
                self.log_file.close()

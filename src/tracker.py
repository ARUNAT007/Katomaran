import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from src.utils import calculate_iou
from src.recognizer import ArcFaceRecognizer
from src.database import VisitorDatabase
from src.logger import EventLogger


class VisitorTrack:
    """
    Represents an active face track over consecutive video frames.
    """
    def __init__(
        self,
        track_id: int,
        face_id: int,
        bbox: List[int],
        start_time: float,
        embedding: Optional[np.ndarray] = None,
        crop: Optional[np.ndarray] = None
    ):
        self.track_id = track_id
        self.face_id = face_id
        self.bbox = bbox
        self.start_time = start_time
        self.last_seen_time = start_time
        self.embedding = embedding
        self.best_crop = crop
        self.hits = 1
        self.lost_frames = 0
        self.entry_logged = False
        self.exit_logged = False


class FaceTracker:
    """
    High-Performance Face Tracker and Visitor Lifecycle Manager.
    Associates face detections across frames using spatial IoU and ArcFace cosine embeddings.
    Manages entry and exit events with database and file logging.
    """

    def __init__(
        self,
        recognizer: ArcFaceRecognizer,
        database: VisitorDatabase,
        logger: EventLogger,
        iou_threshold: float = 0.30,
        similarity_threshold: float = 0.45,
        max_lost_frames: int = 30,
        min_hits_to_confirm: int = 1
    ):
        self.recognizer = recognizer
        self.database = database
        self.logger = logger
        self.iou_threshold = iou_threshold
        self.similarity_threshold = similarity_threshold
        self.max_lost_frames = max_lost_frames
        self.min_hits_to_confirm = min_hits_to_confirm

        self.next_track_id = 1
        self.active_tracks: Dict[int, VisitorTrack] = {}
        
        # Load known visitors gallery from database
        self.gallery: Dict[int, np.ndarray] = self.database.get_registered_gallery()
        
        # Determine starting face_id from database
        self.next_face_id = max(self.gallery.keys(), default=0) + 1

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame: np.ndarray,
        video_time_s: float
    ):
        """
        Update tracker with detections from current frame.
        """
        # Increment lost count for existing active tracks
        for track in self.active_tracks.values():
            track.lost_frames += 1

        unmatched_detections = []

        if len(detections) > 0 and len(self.active_tracks) > 0:
            # Build IoU cost matrix
            active_ids = list(self.active_tracks.keys())
            iou_matrix = np.zeros((len(active_ids), len(detections)), dtype=np.float32)

            for i, tid in enumerate(active_ids):
                t_box = self.active_tracks[tid].bbox
                for j, det in enumerate(detections):
                    iou_matrix[i, j] = calculate_iou(t_box, det["bbox"])

            matched_track_indices = set()
            matched_det_indices = set()

            # Greedy matching in descending order of IoU
            while True:
                max_val = -1.0
                max_i, max_j = -1, -1
                for i in range(len(active_ids)):
                    if i in matched_track_indices:
                        continue
                    for j in range(len(detections)):
                        if j in matched_det_indices:
                            continue
                        if iou_matrix[i, j] > max_val:
                            max_val = iou_matrix[i, j]
                            max_i, max_j = i, j

                if max_val < self.iou_threshold or max_i == -1:
                    break

                matched_track_indices.add(max_i)
                matched_det_indices.add(max_j)

                tid = active_ids[max_i]
                track = self.active_tracks[tid]
                det = detections[max_j]

                # Update track state
                track.bbox = det["bbox"]
                track.last_seen_time = video_time_s
                track.lost_frames = 0
                track.hits += 1

                # If entry hasn't been logged yet and hits criteria met, log entry now
                if not track.entry_logged and track.hits >= self.min_hits_to_confirm:
                    self._log_track_entry(track, frame, video_time_s)

            # Unmatched detections become candidates for new tracks
            for j, det in enumerate(detections):
                if j not in matched_det_indices:
                    unmatched_detections.append(det)
        else:
            unmatched_detections = detections

        # Process unmatched detections: initiate new tracks
        for det in unmatched_detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = bbox
            h_orig, w_orig = frame.shape[:2]
            
            # Safe crop extraction with padding
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w_orig, x2 + pad_x)
            cy2 = min(h_orig, y2 + pad_y)
            
            face_crop = frame[cy1:cy2, cx1:cx2]

            # Extract ArcFace embedding
            embedding = None
            if face_crop.size > 0:
                embedding = self.recognizer.extract_embedding(face_crop)

            # Re-identification against registered visitor gallery
            face_id = None
            if embedding is not None:
                matched_id, similarity = self.recognizer.find_best_match(embedding, self.gallery)
                if matched_id is not None:
                    face_id = matched_id

            # If no match in gallery, assign brand new visitor face_id
            if face_id is None:
                face_id = self.next_face_id
                self.next_face_id += 1
                if embedding is not None:
                    self.gallery[face_id] = embedding

            track = VisitorTrack(
                track_id=self.next_track_id,
                face_id=face_id,
                bbox=bbox,
                start_time=video_time_s,
                embedding=embedding,
                crop=face_crop
            )
            self.active_tracks[self.next_track_id] = track
            self.next_track_id += 1

            if track.hits >= self.min_hits_to_confirm:
                self._log_track_entry(track, frame, video_time_s)

        # Check for expired/exited tracks
        self._check_exits(video_time_s)

    def _log_track_entry(self, track: VisitorTrack, frame: np.ndarray, video_time_s: float):
        """
        Log visitor entry event across database, file logs, and crop storage.
        """
        x1, y1, x2, y2 = track.bbox
        h_orig, w_orig = frame.shape[:2]
        crop = frame[max(0, y1):min(h_orig, y2), max(0, x1):min(w_orig, x2)]
        if crop.size == 0 and track.best_crop is not None:
            crop = track.best_crop

        crop_path = self.logger.log_event(
            face_id=track.face_id,
            event_type="entry",
            video_time_s=video_time_s,
            bbox=track.bbox,
            face_crop=crop
        )

        self.database.register_or_update_visitor(
            face_id=track.face_id,
            entry_time=video_time_s,
            crop_path=crop_path,
            embedding=track.embedding
        )
        self.database.log_event(
            face_id=track.face_id,
            event_type="entry",
            video_time_s=video_time_s,
            bbox=track.bbox,
            crop_path=crop_path
        )
        track.entry_logged = True

    def _check_exits(self, video_time_s: float):
        """
        Detect tracks that have been absent for longer than max_lost_frames and trigger exit events.
        """
        expired_ids = []
        for tid, track in self.active_tracks.items():
            if track.lost_frames >= self.max_lost_frames:
                expired_ids.append(tid)

        for tid in expired_ids:
            track = self.active_tracks.pop(tid)
            if track.entry_logged and not track.exit_logged:
                # Log exit event using last known state
                crop_path = self.logger.log_event(
                    face_id=track.face_id,
                    event_type="exit",
                    video_time_s=track.last_seen_time,
                    bbox=track.bbox,
                    face_crop=track.best_crop
                )
                self.database.update_visitor_exit(
                    face_id=track.face_id,
                    exit_time=track.last_seen_time,
                    crop_path=crop_path
                )
                self.database.log_event(
                    face_id=track.face_id,
                    event_type="exit",
                    video_time_s=track.last_seen_time,
                    bbox=track.bbox,
                    crop_path=crop_path
                )
                track.exit_logged = True

    def flush_all_exits(self, final_time_s: float):
        """
        Invoked on end-of-stream or shutdown: cleanly closes any remaining active tracks.
        """
        for tid, track in list(self.active_tracks.items()):
            if track.entry_logged and not track.exit_logged:
                crop_path = self.logger.log_event(
                    face_id=track.face_id,
                    event_type="exit",
                    video_time_s=final_time_s,
                    bbox=track.bbox,
                    face_crop=track.best_crop
                )
                self.database.update_visitor_exit(
                    face_id=track.face_id,
                    exit_time=final_time_s,
                    crop_path=crop_path
                )
                self.database.log_event(
                    face_id=track.face_id,
                    event_type="exit",
                    video_time_s=final_time_s,
                    bbox=track.bbox,
                    crop_path=crop_path
                )
                track.exit_logged = True
        self.active_tracks.clear()

import sqlite3
import numpy as np
import threading
from typing import Optional, List, Dict, Any, Tuple


class VisitorDatabase:
    """
    High-performance, crash-resilient SQLite database manager for visitor analytics.
    Uses Write-Ahead Logging (WAL) and atomic transactions for consistency across unexpected termination.
    """

    def __init__(self, db_path: str = "visitors.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            isolation_level=None  # autocommit mode / explicit transaction management
        )
        self.conn.row_factory = sqlite3.Row
        self._setup_database()

    def _setup_database(self):
        with self._lock:
            cursor = self.conn.cursor()
            # Enable WAL mode for crash resilience and non-blocking performance
            cursor.execute("PRAGMA journal_mode = WAL;")
            cursor.execute("PRAGMA synchronous = NORMAL;")
            cursor.execute("PRAGMA busy_timeout = 5000;")

            # Table 1: Visitors registry
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS visitors (
                    face_id INTEGER PRIMARY KEY,
                    first_seen_time REAL NOT NULL,
                    last_seen_time REAL NOT NULL,
                    total_visits INTEGER DEFAULT 1,
                    entry_crop_path TEXT,
                    exit_crop_path TEXT,
                    embedding BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Table 2: Events history (every entry and exit)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    face_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    video_time_s REAL NOT NULL,
                    bbox_x1 INTEGER,
                    bbox_y1 INTEGER,
                    bbox_x2 INTEGER,
                    bbox_y2 INTEGER,
                    crop_path TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(face_id) REFERENCES visitors(face_id)
                );
            """)

            # Indexes for fast querying
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_face_id ON events(face_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_event_type ON events(event_type);")

    def register_or_update_visitor(
        self,
        face_id: int,
        entry_time: float,
        crop_path: str,
        embedding: Optional[np.ndarray] = None
    ):
        """
        Register a new visitor or update existing visitor record.
        """
        emb_bytes = embedding.astype(np.float32).tobytes() if embedding is not None else None
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO visitors (face_id, first_seen_time, last_seen_time, total_visits, entry_crop_path, embedding)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(face_id) DO UPDATE SET
                    last_seen_time = excluded.last_seen_time,
                    total_visits = total_visits + 1,
                    entry_crop_path = coalesce(visitors.entry_crop_path, excluded.entry_crop_path),
                    embedding = coalesce(visitors.embedding, excluded.embedding);
            """, (face_id, entry_time, entry_time, crop_path, emb_bytes))

    def update_visitor_exit(
        self,
        face_id: int,
        exit_time: float,
        crop_path: str
    ):
        """
        Update the visitor's exit timestamp and exit crop image path.
        """
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("""
                UPDATE visitors
                SET last_seen_time = ?, exit_crop_path = ?
                WHERE face_id = ?;
            """, (exit_time, crop_path, face_id))

    def log_event(
        self,
        face_id: int,
        event_type: str,
        video_time_s: float,
        bbox: List[int],
        crop_path: str
    ):
        """
        Log an entry or exit event in the events table with bounding box coordinates.
        """
        x1, y1, x2, y2 = bbox if len(bbox) == 4 else (0, 0, 0, 0)
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO events (face_id, event_type, video_time_s, bbox_x1, bbox_y1, bbox_x2, bbox_y2, crop_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (face_id, event_type, video_time_s, int(x1), int(y1), int(x2), int(y2), crop_path))

    def get_registered_gallery(self) -> Dict[int, np.ndarray]:
        """
        Load all stored face embeddings into memory for fast re-identification.
        """
        gallery = {}
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT face_id, embedding FROM visitors WHERE embedding IS NOT NULL;")
            rows = cursor.fetchall()
            for r in rows:
                if r["embedding"] is not None:
                    emb = np.frombuffer(r["embedding"], dtype=np.float32)
                    gallery[r["face_id"]] = emb
        return gallery

    def get_total_unique_visitors(self) -> int:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT COUNT(*) AS count FROM visitors;")
            row = cursor.fetchone()
            return row["count"] if row else 0

    def get_all_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT * FROM events ORDER BY video_time_s ASC;")
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def close(self):
        with self._lock:
            if self.conn:
                self.conn.commit()
                self.conn.close()
                self.conn = None

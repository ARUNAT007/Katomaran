import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any


class ArcFaceRecognizer:
    """
    ArcFace Feature Extractor for face recognition and visitor re-identification.
    Generates 512-dimensional L2-normalized embedding vectors.
    """

    def __init__(
        self,
        model_path: str = "models/arcface.onnx",
        num_threads: int = 4,
        similarity_threshold: float = 0.45
    ):
        self.model_path = model_path
        self.num_threads = num_threads
        self.similarity_threshold = similarity_threshold
        self._init_session()

    def _init_session(self):
        import onnxruntime as ort

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"ArcFace model file not found at: {self.model_path}")

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    def preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        """
        Resize face crop to 112x112 and normalize:
        ArcFace standard: (img - 127.5) / 128.0, RGB format, shape [1, 3, 112, 112]
        """
        resized = cv2.resize(face_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        norm = (rgb - 127.5) / 128.0
        blob = norm.transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)
        return blob

    def extract_embedding(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract a 512-d unit-normalized embedding vector for a cropped face.
        """
        if face_bgr is None or face_bgr.size == 0 or face_bgr.shape[0] < 8 or face_bgr.shape[1] < 8:
            return None

        blob = self.preprocess(face_bgr)
        outputs = self.session.run(None, {self.input_name: blob})[0]
        embedding = outputs[0]  # [512]

        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 1e-6:
            embedding = embedding / norm
        else:
            embedding = np.zeros_like(embedding)

        return embedding

    @staticmethod
    def compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two unit-normalized embeddings.
        Values range from -1.0 to 1.0 (typically 0.35 - 0.90 for faces).
        """
        if emb1 is None or emb2 is None:
            return 0.0
        return float(np.dot(emb1, emb2))

    def find_best_match(
        self,
        query_emb: np.ndarray,
        gallery: Dict[int, np.ndarray]
    ) -> Tuple[Optional[int], float]:
        """
        Find closest matching face_id in registered visitor gallery.
        Returns: (best_id, max_similarity)
        """
        if query_emb is None or len(gallery) == 0:
            return None, 0.0

        best_id = None
        max_sim = -1.0

        for face_id, stored_emb in gallery.items():
            sim = self.compute_similarity(query_emb, stored_emb)
            if sim > max_sim:
                max_sim = sim
                best_id = face_id

        if max_sim >= self.similarity_threshold:
            return best_id, max_sim
        return None, max_sim

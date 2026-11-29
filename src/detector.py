import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from src.utils import letterbox, scale_coords


class YOLOFaceDetector:
    """
    High-Performance YOLO Face Detector supporting both ONNX Runtime (CPU-optimized)
    and PyTorch / Ultralytics execution backends.
    """

    def __init__(
        self,
        model_path: str = "models/yolov8n-face.onnx",
        backend: str = "onnx",
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        input_size: Tuple[int, int] = (640, 640),
        num_threads: int = 4
    ):
        self.model_path = model_path
        self.backend = backend.lower()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.num_threads = num_threads

        # Suppress Ultralytics config errors by setting custom directory
        os.environ["YOLO_CONFIG_DIR"] = os.path.abspath("./.yolo_config")

        if self.backend == "onnx":
            self._init_onnx()
        elif self.backend == "pytorch":
            self._init_pytorch()
        else:
            raise ValueError(f"Unsupported backend '{backend}'. Choose 'onnx' or 'pytorch'.")

    def _init_onnx(self):
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"ONNX model file not found at: {self.model_path}")

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    def _init_pytorch(self):
        from ultralytics import YOLO
        import torch

        torch.set_num_threads(self.num_threads)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"PyTorch model file not found at: {self.model_path}")
        self.model = YOLO(self.model_path)

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces in the given BGR image frame.
        Returns:
            List of dicts: [{"bbox": [x1, y1, x2, y2], "confidence": float, "class_id": 0}]
        """
        if self.backend == "onnx":
            return self._detect_onnx(frame)
        else:
            return self._detect_pytorch(frame)

    def _detect_onnx(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        orig_h, orig_w = frame.shape[:2]

        # Letterbox image to input size
        padded_img, ratio, (dw, dh) = letterbox(frame, new_shape=self.input_size, auto=False)
        blob = padded_img[:, :, ::-1].astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)

        # Run ONNX inference
        outputs = self.session.run(None, {self.input_name: blob})[0]
        # Output shape is typically [1, 5, 8400] for yolov8n-face (cx, cy, w, h, score)
        pred = outputs[0].T  # [8400, 5]

        scores = pred[:, 4]
        mask = scores >= self.conf_threshold
        if not np.any(mask):
            return []

        pred = pred[mask]
        scores = scores[mask]

        cx = pred[:, 0]
        cy = pred[:, 1]
        w = pred[:, 2]
        h = pred[:, 3]

        # Convert cx, cy, w, h in padded coordinates to x1, y1, x2, y2
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        coords = np.stack([x1, y1, x2, y2], axis=1)
        coords = scale_coords(self.input_size, coords, (orig_h, orig_w), ratio_pad=(ratio, (dw, dh)))

        boxes_wh = np.zeros_like(coords)
        boxes_wh[:, 0] = coords[:, 0]
        boxes_wh[:, 1] = coords[:, 1]
        boxes_wh[:, 2] = coords[:, 2] - coords[:, 0]
        boxes_wh[:, 3] = coords[:, 3] - coords[:, 1]

        # OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            boxes_wh.tolist(),
            scores.tolist(),
            score_threshold=self.conf_threshold,
            nms_threshold=self.iou_threshold
        )

        detections = []
        if len(indices) > 0:
            for idx in indices.flatten():
                box = coords[idx]
                x1_val = max(0, int(round(box[0])))
                y1_val = max(0, int(round(box[1])))
                x2_val = min(orig_w, int(round(box[2])))
                y2_val = min(orig_h, int(round(box[3])))
                
                # Check for positive area
                if (x2_val - x1_val) > 4 and (y2_val - y1_val) > 4:
                    detections.append({
                        "bbox": [x1_val, y1_val, x2_val, y2_val],
                        "confidence": float(scores[idx]),
                        "class_id": 0
                    })

        return detections

    def _detect_pytorch(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        orig_h, orig_w = frame.shape[:2]
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size[0],
            device="cpu",
            verbose=False
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for b in boxes:
                xyxy = b.xyxy[0].cpu().numpy()
                conf = float(b.conf[0].cpu().numpy())
                x1_val = max(0, int(round(xyxy[0])))
                y1_val = max(0, int(round(xyxy[1])))
                x2_val = min(orig_w, int(round(xyxy[2])))
                y2_val = min(orig_h, int(round(xyxy[3])))
                if (x2_val - x1_val) > 4 and (y2_val - y1_val) > 4:
                    detections.append({
                        "bbox": [x1_val, y1_val, x2_val, y2_val],
                        "confidence": conf,
                        "class_id": 0
                    })
        return detections

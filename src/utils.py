import cv2
import numpy as np
from datetime import datetime
from typing import Tuple, List, Optional


def calculate_iou(boxA: List[float], boxB: List[float]) -> float:
    """
    Calculate the Intersection over Union (IoU) of two bounding boxes.
    Boxes are in format [x1, y1, x2, y2].
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interWidth = max(0.0, xB - xA)
    interHeight = max(0.0, yB - yA)
    interArea = interWidth * interHeight

    boxAArea = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    unionArea = boxAArea + boxBArea - interArea
    if unionArea <= 0.0:
        return 0.0
    return float(interArea / unionArea)


def letterbox(
    im: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scaleFill: bool = False,
    scaleup: bool = True,
    stride: int = 32
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    Resize and pad image while meeting stride-multiple constraints.
    Returns: (resized_image, ratio, (dw, dh))
    """
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def scale_coords(
    img1_shape: Tuple[int, int],
    coords: np.ndarray,
    img0_shape: Tuple[int, int],
    ratio_pad=None
) -> np.ndarray:
    """
    Rescale coordinates (xyxy) from img1_shape to img0_shape.
    """
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    coords[:, 0] = np.clip(coords[:, 0], 0, img0_shape[1])
    coords[:, 1] = np.clip(coords[:, 1], 0, img0_shape[0])
    coords[:, 2] = np.clip(coords[:, 2], 0, img0_shape[1])
    coords[:, 3] = np.clip(coords[:, 3], 0, img0_shape[0])
    return coords


def get_current_date_str() -> str:
    """Returns date string in YYYY-MM-DD format."""
    return datetime.now().strftime("%Y-%m-%d")


def draw_visitor_overlay(
    frame: np.ndarray,
    active_tracks: dict,
    fps: float,
    unique_visitors_count: int,
    frame_idx: int,
    video_time_s: float
) -> np.ndarray:
    """
    Draw bounding boxes, track IDs, statistics banner on display frame.
    """
    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]

    # Draw top dashboard banner
    banner_height = 50
    cv2.rectangle(vis_frame, (0, 0), (w, banner_height), (20, 20, 24), -1)
    
    # Stats text
    stats_text = f"FPS: {fps:5.1f} | Visitors Count: {unique_visitors_count} | Active: {len(active_tracks)} | Time: {video_time_s:6.2f}s | Frame: {frame_idx}"
    cv2.putText(
        vis_frame, stats_text, (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 128), 2, cv2.LINE_AA
    )

    # Draw active bounding boxes
    for track_id, track in active_tracks.items():
        bbox = track.get("bbox", [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = map(int, bbox)
            color = (0, 220, 255)  # Amber / Cyan
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

            label = f"ID: {track_id}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(vis_frame, (x1, max(0, y1 - lh - 8)), (x1 + lw + 6, max(0, y1)), color, -1)
            cv2.putText(
                vis_frame, label, (x1 + 3, max(0, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2, cv2.LINE_AA
            )

    return vis_frame

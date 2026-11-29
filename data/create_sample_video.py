import os
import cv2
import numpy as np


def generate_sample_visitor_video(
    output_path: str = "data/sample_video.mp4",
    duration_s: int = 15,
    fps: int = 30,
    width: int = 1280,
    height: int = 720
):
    """
    Generates a realistic test video for the Visitor Counter Challenge.
    Simulates visitors entering the frame, walking across the scene, and exiting.
    Incorporates actual human face crops to ensure genuine YOLO face detection and ArcFace embeddings.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load face templates
    face_img1_path = "data/faces/face1.jpg"
    face_img2_path = "data/faces/face2.jpg"

    face_templates = []
    if os.path.exists(face_img2_path):
        f2 = cv2.imread(face_img2_path)
        # We previously detected 6 faces in face2.jpg:
        # Box 1: [1132, 267, 100, 131]
        # Box 2: [467, 269, 106, 145]
        # Box 3: [50, 265, 118, 131]
        face_templates.append(f2[267:267+131, 1132:1132+100])
        face_templates.append(f2[269:269+145, 467:467+106])
        face_templates.append(f2[265:265+131, 50:50+118])

    if os.path.exists(face_img1_path):
        f1 = cv2.imread(face_img1_path)
        face_templates.append(f1[200:360, 200:360])

    if not face_templates:
        # Fallback synthetic face if image files not present
        dummy = np.full((120, 100, 3), (180, 190, 220), dtype=np.uint8)
        cv2.circle(dummy, (35, 45), 8, (40, 40, 40), -1)
        cv2.circle(dummy, (65, 45), 8, (40, 40, 40), -1)
        cv2.ellipse(dummy, (50, 85), (20, 10), 0, 0, 180, (50, 50, 180), -1)
        face_templates = [dummy]

    # Create video writer (mp4v codec)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))

    total_frames = duration_s * fps

    # Visitor scenarios:
    # 1. Person 1: enters frame 15 (0.5s), exits frame 135 (4.5s), template 0
    # 2. Person 2: enters frame 90 (3.0s), exits frame 240 (8.0s), template 1
    # 3. Person 3: enters frame 210 (7.0s), exits frame 390 (13.0s), template 2
    scenarios = [
        {"start_frame": 15, "end_frame": 135, "template": face_templates[0 % len(face_templates)],
         "start_pos": (-120, 240), "end_pos": (width + 50, 250)},
        {"start_frame": 90, "end_frame": 240, "template": face_templates[1 % len(face_templates)],
         "start_pos": (width + 50, 220), "end_pos": (-120, 230)},
        {"start_frame": 210, "end_frame": 390, "template": face_templates[2 % len(face_templates)],
         "start_pos": (150, height + 50), "end_pos": (850, -150)}
    ]

    print(f"[Video Generator] Generating {duration_s}s test video ({total_frames} frames, {width}x{height} @ {fps}fps)...")

    for f_idx in range(total_frames):
        # Create subtle textured office/indoor background
        frame = np.full((height, width, 3), (235, 238, 240), dtype=np.uint8)
        # Background decor lines (walls, doorway)
        cv2.line(frame, (0, 180), (width, 180), (210, 215, 220), 2)
        cv2.rectangle(frame, (400, 180), (600, height), (220, 225, 230), -1)
        cv2.rectangle(frame, (400, 180), (600, height), (190, 195, 205), 3)

        for person in scenarios:
            s_f = person["start_frame"]
            e_f = person["end_frame"]
            if s_f <= f_idx <= e_f:
                progress = (f_idx - s_f) / max(1, (e_f - s_f))
                sx, sy = person["start_pos"]
                ex, ey = person["end_pos"]
                curr_x = int(sx + progress * (ex - sx))
                curr_y = int(sy + progress * (ey - sy))

                tpl = person["template"]
                th, tw = tpl.shape[:2]

                # Draw person torso below face
                torso_y1 = curr_y + th
                torso_y2 = min(height, torso_y1 + 180)
                torso_x1 = max(0, curr_x - 30)
                torso_x2 = min(width, curr_x + tw + 30)
                if torso_y2 > torso_y1 and torso_x2 > torso_x1:
                    cv2.rectangle(frame, (torso_x1, torso_y1), (torso_x2, torso_y2), (80, 80, 100), -1)

                # Overlay face template with boundary checks
                y1 = max(0, curr_y)
                y2 = min(height, curr_y + th)
                x1 = max(0, curr_x)
                x2 = min(width, curr_x + tw)

                tpl_y1 = y1 - curr_y
                tpl_y2 = tpl_y1 + (y2 - y1)
                tpl_x1 = x1 - curr_x
                tpl_x2 = tpl_x1 + (x2 - x1)

                if y2 > y1 and x2 > x1:
                    frame[y1:y2, x1:x2] = tpl[tpl_y1:tpl_y2, tpl_x1:tpl_x2]

        out.write(frame)

    out.release()
    print(f"[Video Generator] Successfully generated: {output_path} ({os.path.getsize(output_path)} bytes)")


if __name__ == "__main__":
    generate_sample_visitor_video()

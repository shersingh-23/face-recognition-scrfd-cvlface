import os
import cv2
import numpy as np
import pickle
import time
import sys

from cvlface_pkg.scrfd_wrapper2 import SCRFDDetectorMax
from cvlface_pkg.cvlface_onnx import CVLFaceONNX

# ===============================
# CONFIG
# ===============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCRFD_MODEL_PATH = os.path.join(BASE_DIR, "models", "det_10g.onnx")
RECOGNITION_MODEL_PATH = os.path.join(BASE_DIR, "models", "cvlface.onnx")
VECTOR_DB_PATH = os.path.join(BASE_DIR, "vector_db.pkl")

INPUT_VIDEO_PATH = os.path.join(BASE_DIR, "test_video.mp4")
OUTPUT_VIDEO_PATH = os.path.join(BASE_DIR, "output_video.mp4")

GREEN_THRESHOLD = 0.8
ORANGE_THRESHOLD = 0.45

# ===============================
# LOAD MODELS
# ===============================

print("Loading models...")

detector = SCRFDDetectorMax(SCRFD_MODEL_PATH)
recognizer = CVLFaceONNX(RECOGNITION_MODEL_PATH, use_gpu=False)

with open(VECTOR_DB_PATH, "rb") as f:
    vector_db = pickle.load(f)

print("Models and database loaded.")

# ===============================
# VIDEO SETUP
# ===============================

cap = cv2.VideoCapture(INPUT_VIDEO_PATH)

if not cap.isOpened():
    raise ValueError("Failed to open video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps_video = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps_video, (width, height))

print(f"Total frames in video: {total_frames}")
print("Processing video...\n")

frame_count = 0
start_time = time.time()

# ===============================
# FRAME LOOP
# ===============================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    detections = detector.detect(frame)

    for det in detections:

        bbox = det["bbox"]
        landmarks = det["keypoints"]
        x1, y1, x2, y2 = bbox.astype(int)

        embedding, quality = recognizer.get_embedding(
            frame,
            landmarks,
            normalized=True,
            return_quality=True
        )

        if embedding is None:
            continue

        # ===============================
        # MATCHING
        # ===============================

        best_match = "Unknown"
        best_score = -1

        for name, db_embedding in vector_db.items():
            similarity = float(np.dot(embedding, db_embedding))

            if similarity > best_score:
                best_score = similarity
                best_match = name

        # ===============================
        # THRESHOLD LOGIC
        # ===============================

        if best_score > GREEN_THRESHOLD:
            label = f"{best_match} ({best_score:.2f})"
            color = (0, 255, 0)

        elif best_score > ORANGE_THRESHOLD:
            label = f"{best_match} ({best_score:.2f})"
            color = (0, 165, 255)

        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    out.write(frame)

    # ===============================
    # TERMINAL PROGRESS (NO VIDEO DRAW)
    # ===============================

    elapsed_time = time.time() - start_time
    processing_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
    progress_percent = (frame_count / total_frames) * 100 if total_frames > 0 else 0

    sys.stdout.write(
        f"\rProcessed: {frame_count}/{total_frames} "
        f"({progress_percent:.2f}%) | FPS: {processing_fps:.2f}"
    )
    sys.stdout.flush()

cap.release()
out.release()

print("\n\nDone.")
print(f"Total processed frames: {frame_count}")
print("Output saved to:", OUTPUT_VIDEO_PATH)
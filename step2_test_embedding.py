import cv2
import os
import numpy as np

from cvlface_pkg.scrfd_wrapper2 import SCRFDDetectorMax
from cvlface_pkg.cvlface_onnx import CVLFaceONNX

# ===============================
# SAFE BASE DIRECTORY (Important)
# ===============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCRFD_MODEL_PATH = os.path.join(BASE_DIR, "models", "det_10g.onnx")
RECOGNITION_MODEL_PATH = os.path.join(BASE_DIR, "models", "cvlface.onnx")
TEST_IMAGE_PATH = os.path.join(BASE_DIR, "celebrity_images", "test.jpg")

print("Loading models...")

# ===============================
# LOAD MODELS
# ===============================

if not os.path.exists(SCRFD_MODEL_PATH):
    raise FileNotFoundError(f"SCRFD model not found: {SCRFD_MODEL_PATH}")

if not os.path.exists(RECOGNITION_MODEL_PATH):
    raise FileNotFoundError(f"Recognition model not found: {RECOGNITION_MODEL_PATH}")

detector = SCRFDDetectorMax(SCRFD_MODEL_PATH)
recognizer = CVLFaceONNX(RECOGNITION_MODEL_PATH, use_gpu=False)

print("Models loaded successfully.\n")

# ===============================
# LOAD IMAGE
# ===============================

if not os.path.exists(TEST_IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {TEST_IMAGE_PATH}")

img = cv2.imread(TEST_IMAGE_PATH)

if img is None:
    raise ValueError("Failed to read image. Check image path.")

# ===============================
# FACE DETECTION
# ===============================

detections = detector.detect(img)

if len(detections) == 0:
    print("No face detected.")
    exit()

print(f"Faces detected: {len(detections)}")

# Take first face
det = detections[0]
landmarks = det["keypoints"]

# ===============================
# EMBEDDING EXTRACTION
# ===============================

embedding, quality = recognizer.get_embedding(
    img,
    landmarks,
    normalized=True,
    return_quality=True
)

if embedding is None:
    print("Embedding extraction failed.")
else:
    print("Embedding shape:", embedding.shape)
    print("Embedding norm:", np.linalg.norm(embedding))
    print("Quality score:", quality)
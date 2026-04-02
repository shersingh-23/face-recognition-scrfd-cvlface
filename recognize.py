import os
import cv2
import numpy as np
import pickle

from cvlface_pkg.scrfd_wrapper2 import SCRFDDetectorMax
from cvlface_pkg.cvlface_onnx import CVLFaceONNX

# ===============================
# SAFE BASE DIRECTORY
# ===============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCRFD_MODEL_PATH = os.path.join(BASE_DIR, "models", "det_10g.onnx")
RECOGNITION_MODEL_PATH = os.path.join(BASE_DIR, "models", "cvlface.onnx")
VECTOR_DB_PATH = os.path.join(BASE_DIR, "vector_db.pkl")

# 🔥 OPTION 2 — Use existing enrolled image
TEST_IMAGE_PATH = os.path.join(
    BASE_DIR,
    "celebrity_images",
    "Elon Musk",     # Change name if needed
    "1.webp"         # Change filename if needed
)

SIMILARITY_THRESHOLD = 0.45

print("Loading models...")

# ===============================
# LOAD MODELS
# ===============================

detector = SCRFDDetectorMax(SCRFD_MODEL_PATH)
recognizer = CVLFaceONNX(RECOGNITION_MODEL_PATH, use_gpu=False)

print("Loading vector database...")

with open(VECTOR_DB_PATH, "rb") as f:
    vector_db = pickle.load(f)

print("Database loaded. Total identities:", len(vector_db))

# ===============================
# LOAD TEST IMAGE
# ===============================

if not os.path.exists(TEST_IMAGE_PATH):
    raise FileNotFoundError(f"Test image not found: {TEST_IMAGE_PATH}")

img = cv2.imread(TEST_IMAGE_PATH)

if img is None:
    raise ValueError("Failed to load image.")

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
    exit()

print("Quality score:", quality)

# ===============================
# MATCHING
# ===============================

best_match = None
best_score = -1

print("\nSimilarity Scores:")

for name, db_embedding in vector_db.items():

    similarity = np.dot(embedding, db_embedding)

    print(f"{name}: {similarity:.4f}")

    if similarity > best_score:
        best_score = similarity
        best_match = name

print("\nBest Match:", best_match)
print("Best Similarity:", best_score)

if best_score >= SIMILARITY_THRESHOLD:
    print("✅ Identity Confirmed:", best_match)
else:
    print("❌ Unknown Person")
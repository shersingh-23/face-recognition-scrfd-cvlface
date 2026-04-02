import os
import cv2
import numpy as np
import pickle

from cvlface_pkg.scrfd_wrapper2 import SCRFDDetectorMax
from cvlface_pkg.cvlface_onnx import CVLFaceONNX

# ===============================
# CONFIG
# ===============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCRFD_MODEL_PATH = os.path.join(BASE_DIR, "models", "det_10g.onnx")
RECOGNITION_MODEL_PATH = os.path.join(BASE_DIR, "models", "cvlface.onnx")
DATASET_DIR = os.path.join(BASE_DIR, "celebrity_images")

VECTOR_DB_PATH = os.path.join(BASE_DIR, "vector_db.pkl")

print("Loading models...")

detector = SCRFDDetectorMax(SCRFD_MODEL_PATH)
recognizer = CVLFaceONNX(RECOGNITION_MODEL_PATH, use_gpu=False)

print("Models loaded.\n")

# ===============================
# ENROLLMENT
# ===============================

vector_db = {}

for person_name in os.listdir(DATASET_DIR):

    person_path = os.path.join(DATASET_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f"\nEnrolling: {person_name}")

    embeddings = []
    qualities = []

    for img_name in os.listdir(person_path):

        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        detections = detector.detect(img)

        if len(detections) == 0:
            print(f"⚠ No face detected in {img_name}")
            continue

        # Use largest face
        areas = [
            (det["bbox"][2] - det["bbox"][0]) *
            (det["bbox"][3] - det["bbox"][1])
            for det in detections
        ]

        largest_idx = np.argmax(areas)
        landmarks = detections[largest_idx]["keypoints"]

        embedding, quality = recognizer.get_embedding(
            img,
            landmarks,
            normalized=True,
            return_quality=True
        )

        if embedding is None:
            continue

        embeddings.append(embedding)
        qualities.append(quality)

        print(f"{img_name} → Quality: {quality:.2f}")

    if len(embeddings) < 2:
        print("❌ Not enough valid images. Skipping.")
        continue

    embeddings = np.array(embeddings)
    qualities = np.array(qualities)

    # ===============================
    # WEIGHTED AVERAGING
    # ===============================

    weights = qualities / np.sum(qualities)
    final_embedding = np.sum(embeddings * weights[:, np.newaxis], axis=0)

    # Normalize final embedding
    final_embedding = final_embedding / np.linalg.norm(final_embedding)

    vector_db[person_name] = final_embedding

    print(f"✅ Enrolled {person_name}")
    print("Final embedding norm:", np.linalg.norm(final_embedding))

# ===============================
# SAVE DATABASE
# ===============================

with open(VECTOR_DB_PATH, "wb") as f:
    pickle.dump(vector_db, f)

print("\n🎉 Enrollment complete.")
print("Vector DB saved at:", VECTOR_DB_PATH)
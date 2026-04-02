import cv2
import os

from cvlface_pkg.scrfd_wrapper2 import SCRFDDetectorMax

# ===============================
# CONFIG
# ===============================

SCRFD_MODEL_PATH = "models/det_10g.onnx"
TEST_IMAGE_PATH = "celebrity_images/Narendra Modi/1.jpg"   # change to your image

# ===============================
# LOAD MODEL
# ===============================

print("Loading SCRFD...")
detector = SCRFDDetectorMax(SCRFD_MODEL_PATH)

# ===============================
# LOAD IMAGE
# ===============================

if not os.path.exists(TEST_IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {TEST_IMAGE_PATH}")

img = cv2.imread(TEST_IMAGE_PATH)

# ===============================
# DETECTION
# ===============================

detections = detector.detect(img)

print(f"Total faces detected: {len(detections)}")

for det in detections:
    bbox = det["bbox"]
    kps = det["keypoints"]

    x1, y1, x2, y2 = bbox.astype(int)

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for (x, y) in kps:
        cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)

cv2.imwrite("detection_result.jpg", img)
print("Saved detection_result.jpg")
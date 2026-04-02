# Face Recognition System (SCRFD + CVLFace)

<p align="center">
  <b>High-Performance Face Detection and Recognition using SCRFD and CVLFace (ONNX + OpenCV)</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue">
  <img src="https://img.shields.io/badge/OpenCV-4.x-orange">
  <img src="https://img.shields.io/badge/ONNX-Runtime-green">
</p>

---

## Demo

### GIF Preview

<p align="center">
  <img src="https://github.com/shersingh-23/face-recognition-scrfd-cvlface/blob/main/multiface.gif" width="700">
</p>

---

## Features

* Face detection using SCRFD (ONNX)
* Face recognition using CVLFace embeddings
* Enrollment system for building a face database
* Cosine similarity-based matching
* Real-time video face recognition
* Confidence-based labeling
* Persistent vector database (vector_db.pkl)
* CPU and GPU support via ONNX Runtime

---

## Project Structure

```bash
.
├── celebrity_images/
├── cvlface_pkg/
├── models/
├── Test_Image_Output/
├── Video_Outputs/
├── enroll.py
├── recognize.py
├── video_recognize.py
├── step1_test_detection.py
├── step2_test_embedding.py
├── vector_db.pkl
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/shersingh-23/face-recognition-scrfd-cvlface.git
cd face-recognition-scrfd-cvlface

pip install -r requirements.txt
```

---

## Enrollment (Create Face Database)

```bash
python enroll.py
```

This step:

* Detects faces using SCRFD
* Extracts embeddings using CVLFace
* Stores the embeddings in vector_db.pkl

---

## Image Recognition

```bash
python recognize.py
```

This step:

* Detects face
* Extracts embedding
* Matches with database
* Outputs best match and similarity score

---

## Video Recognition

```bash
python video_recognize.py
```

This step:

* Processes video frame-by-frame
* Detects and recognizes faces
* Saves output video

---

## How It Works

1. Face detection using SCRFD
2. Keypoint extraction
3. Embedding generation using CVLFace
4. Similarity comparison with stored embeddings
5. Identity assignment based on thresholds

---

## Recognition Thresholds

| Similarity Score | Result  |
| ---------------- | ------- |
| > 0.80           | Known   |
| 0.45 – 0.80      | Similar |
| < 0.45           | Unknown |

---

## Tech Stack

* Python
* OpenCV
* NumPy
* ONNX Runtime
* SCRFD
* CVLFace

---

## Future Improvements

* Face tracking integration
* Webcam real-time recognition
* Web application deployment
* Model optimization

---

## License

This project is for educational and research purposes.

---

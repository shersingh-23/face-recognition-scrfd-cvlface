# 🚀 Face Recognition System (SCRFD + CVLFace)

<p align="center">
  <b>High-Performance Face Detection & Recognition using SCRFD + CVLFace (ONNX + OpenCV)</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue">
  <img src="https://img.shields.io/badge/OpenCV-4.x-orange">
  <img src="https://img.shields.io/badge/ONNX-Runtime-green">
</p>

---

## 🎥 Demo

### 🔹 GIF Preview

<p align="center">
  <img src="Video_Outputs/demo.gif" width="700">
</p>

---

### 🔹 Full Video

https://github.com/shersingh-23/face-recognition-scrfd-cvlface/assets/your-video-link.mp4

---

## ✨ Features

* 🔍 Face Detection using **SCRFD (ONNX)**
* 🧠 Face Recognition using **CVLFace embeddings**
* 🧾 Enrollment system (build your own dataset)
* 🎯 Cosine similarity matching
* 🎥 Real-time video recognition
* 🎨 Confidence-based labeling
* 📦 Vector database (`vector_db.pkl`)
* ⚡ Fast inference (CPU/GPU supported)

---

## 🧱 Project Structure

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

## ⚙️ Installation

```bash
git clone https://github.com/shersingh-23/face-recognition-scrfd-cvlface.git
cd face-recognition-scrfd-cvlface

pip install -r requirements.txt
```

---

## 🧾 Step 1: Enrollment

```bash
python enroll.py
```

✔ Detect faces
✔ Extract embeddings
✔ Save database

---

## 🖼️ Step 2: Image Recognition

```bash
python recognize.py
```

✔ Shows similarity scores
✔ Identifies person

---

## 🎥 Step 3: Video Recognition

```bash
python video_recognize.py
```

✔ Real-time recognition
✔ Saves output video

---

## 🧠 How It Works

1. Detect face (SCRFD)
2. Extract embedding (CVLFace)
3. Compare with database
4. Assign identity

---

## 📊 Recognition Threshold

| Score  | Result     |
| ------ | ---------- |
| > 0.80 | 🟢 Known   |
| > 0.45 | 🟠 Similar |
| < 0.45 | 🔴 Unknown |

---

## 🛠️ Tech Stack

* Python
* OpenCV
* NumPy
* ONNX Runtime

---

## 🚀 Future Improvements

* Face tracking
* Web app
* Webcam support

---

## ⭐ Star this repo if you like it!

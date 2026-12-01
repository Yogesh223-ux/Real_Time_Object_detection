# Real_Time_Object_detection
Built and evaluated machine learning and AI models using Python, Scikit-learn, PyTorch, TensorFlow, YOLOv8, and Stable Diffusion. Developed projects in computer vision, generative AI, and predictive modeling
# 🚀 Real-Time Object Detection Using YOLOv8

A Python-based **Real-Time Object Detection System** that uses YOLOv8 and OpenCV to detect and identify objects through a live webcam feed. The project supports multiple YOLOv8 model variants, allowing users to experiment with different model sizes and compare their detection performance.

## 📌 Project Overview

This project implements real-time object detection using the YOLOv8 (You Only Look Once) deep learning architecture.

It captures live video from a webcam, processes frames using a YOLOv8 model, and identifies objects with bounding boxes, class labels, and confidence scores.

The system is designed to explore the relationship between model size, inference speed, and real-time detection performance.

## ✨ Features

- **Real-Time Detection:** Detects objects using a live webcam feed.
- **Multiple YOLOv8 Models:** Supports Nano, Small, Medium, Large, and XLarge variants.
- **Bounding Boxes:** Highlights detected objects in the video frame.
- **Confidence Scores:** Displays confidence values for detected objects.
- **FPS Calculation:** Calculates and displays frames per second.
- **Inference Time:** Measures model inference execution time.
- **Object Counting:** Counts the detected objects.
- **Dynamic Model Switching:** Switch between YOLOv8 models without restarting the program.
- **Performance Monitoring:** Displays model information and detection statistics.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 | Object detection |
| OpenCV | Webcam access and image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Threading | Background inference execution |

## 🧠 YOLOv8 Models Supported

The project supports five YOLOv8 model variants:

| Model | Key | Description |
|---|---|---|
| YOLOv8 Nano | `n` | Lightweight model |
| YOLOv8 Small | `s` | Small model |
| YOLOv8 Medium | `m` | Medium-sized model |
| YOLOv8 Large | `l` | Large model |
| YOLOv8 XLarge | `x` | Extra-large model |

Users can switch between these models while the application is running.

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/real-time-object-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd real-time-object-detection
```

### 3. Install Required Libraries

```bash
pip install opencv-python ultralytics numpy pandas
```

### 4. Run the Project

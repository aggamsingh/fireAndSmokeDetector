# Real-Time Fire & Smoke Detection Pipeline Using Custom YOLOv8 Medium Architecture

## 📋 Project Overview
Early fire detection is a critical requirement across industrial, urban, and environmental settings, where response latency directly impacts safety outcomes. This project delivers an end-to-end computer vision solution engineered to identify active fires and developing smoke plumes in real-time.

Unlike standard object detection tasks, fire and smoke tracking deals with highly fluid, amorphous, and semi-transparent features (smoke) alongside highly variable thermal intensities and lighting conditions (fire). This ecosystem spans the full machine learning lifecycle: custom dataset orchestration, architectural tuning, PyTorch model training via hardware accelerators, and edge-device inference optimization.

---

## 🛠️ Complete Technical Stack & Dependencies

The project is built entirely on production-grade libraries optimized for deep learning and high-throughput image processing.

### Core Architecture & Frameworks
* **Ultralytics YOLOv8 (Medium Variant - `yolov8m`):** Selected as the base architecture to strike an ideal balance between spatial feature representation (25.8 Million parameters) and rapid inference speeds.
* **PyTorch (v2.12.0+cu126):** Serves as the underlying tensor computation and deep learning framework, compiled natively with NVIDIA CUDA support.
* **Torchvision (v0.27.0+cu126):** Utilized for structural image transforms, bounding-box parsing, and model asset handling.

### Hardware Infrastructure
* **Training Environment:** Google Colab Cloud-Compute Node utilizing an **NVIDIA T4 Tensor Core GPU** (16GB VRAM) to handle heavy batch processing and matrix multiplications.
* **Local Deployment Environment:** Host machine powered by an **NVIDIA GeForce RTX 3050 Laptop GPU** (interfaced via CUDA 12.6 core runtimes) achieving low-latency edge inference.

### Supporting Libraries
* **OpenCV-Python (`cv2`):** Manages local video decoding, high-speed camera frame capturing, and UI overlay rendering.
* **Roboflow API Engine:** Used for cloud-to-local dataset synchronization, annotation mapping, and version tracking.
* **Matplotlib & NumPy:** Integrated for training validation parsing, vector math transformations, and statistical loss visualization.

---

## 📊 Dataset Specifications & Augmentation Strategy

### 1. Dataset Scale & Composition
* **Production Corpus:** Comprises an optimized 4,800+ image dataset carefully balanced between active fire vectors, expanding smoke columns, and true-negative background elements (e.g., fog, clouds, shadows, and indoor lighting anomalies) to minimize false positives.
* **Regularization Tuning:** Set dropout metrics to zero (`dropout=0.0`) during configuration to leverage the full representational capacity of the 25.8 Million parameter YOLOv8 Medium network without risk of feature underfitting.

### 2. Augmentation Matrix
To ensure the model remains invariant to scale, orientation, and lighting anomalies, the following real-time data augmentations were injected during the training loop:
* **Mosaic Augmentation (4-image stitch):** Forces the model to identify smaller, distant fire points by creating multi-scale perspective adjustments.
* **MixUp Augmentation:** Blends overlapping image layers to assist the network in recognizing low-opacity, faint, or developing smoke vectors.
* **HSV Color-Space Jittering:** Dynamically alters Hue, Saturation, and Value to mimic varying lighting environments, solar glares, and indoor reflections.

---

## 📈 Model Performance & Validation Analytics

The network converged successfully over a continuous **50-epoch training sequence**, yielding strong stabilization across all localized and global bounding box coordinates.

### Key Metrics Summary
* **Overall System mAP50:** `63.7%`
* **💨 Smoke-Class mAP50:** **`70.3%`** *(Highly optimized for non-rigid structural features)*
* **🔥 Fire-Class mAP50:** `57.1%`
* **Inference Latency:** **`11.0 ms` per frame** ➔ Processing throughput equivalent to **~90 Frames Per Second (FPS)**, easily exceeding standard real-time deployment requirements.

### Visual Performance Graphs
The pipeline automatically generated these validation matrices during training to prove model stability:

| Metric Convergence Over Time (`results.png`) | Precision Distribution Grid (`confusion_matrix.png`) |
| :---: | :---: |
| ![Training Convergence](assets/results.png) | ![Confusion Matrix](assets/confusion_matrix.png) |

---

## 📁 Project Directory Layout
```text
📂 Fire-and-Smoke-Detection-YOLOv8/
├── 📂 weights/
│   └── 📄 best.pt                  # Optimized 52MB weights containing 25.8M parameters
├── 📂 assets/
│   ├── 📄 results.png              # Precision, Recall, and Loss charts over 50 epochs
│   └── 📄 confusion_matrix.png     # Ground-truth vs Predicted classification matrix
├── 📄 train_fire_smoke.ipynb       # Original Google Colab training pipeline notebook
├── 📄 detect_local.py              # Local real-time GPU inference script (Webcam/Video support)
├── 📄 .gitignore                   # Prevents tracking heavy data caches and zip binaries
└── 📄 README.md                    # Comprehensive technical submission documentation

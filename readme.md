# 🧠 Real-Time Emotion & State Monitoring System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-ee4c2c)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-lightgrey)
![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📖 Overview

This project implements a **real-time, low-latency emotion recognition pipeline** designed for embedded environments (e.g., Driver Monitoring Systems, Patient Care).

Unlike traditional CNN-based approaches (like ResNet or VGG), this system leverages a **Vision Transformer (ViT-Base)** architecture to capture global facial dependencies and micro-expressions. The pipeline is optimized for edge deployment using **ONNX Runtime**, enabling high-speed inference compatible with **CAN bus** integration protocols.

## ✨ Key Features

* **⚡ State-of-the-Art Architecture:** Utilizes a custom-head Vision Transformer (ViT) fine-tuned for 7-class emotion classification (Anger, Disgust, Fear, Happy, Sad, Surprise, Neutral).
* **🎯 Precision ROI Extraction:** Integrated **MediaPipe FaceMesh** (468 landmarks) with an intelligent **20% dynamic padding algorithm** to ensure consistent facial alignment even under extreme head poses (yaw/pitch/roll).
* **🚀 Edge-Optimized Inference:** Full support for **ONNX export**, reducing model weight and latency for deployment on CPU-constrained devices.
* **🔌 Embedded Ready:** Designed with a modular architecture to interface with **CAN bus** signals for real-time state reporting in automotive or IoT setups.

## 🛠️ System Architecture

The pipeline follows a sequential "Detect-Crop-Classify" logic optimized for real-time performance:

```mermaid
graph LR
    A[Input Stream] -->|Frame| B(MediaPipe FaceMesh)
    B -->|468 Landmarks| C{Face Detected?}
    C -->|Yes| D[Dynamic ROI Crop + 20% Padding]
    D -->|Resize 224x224| E[ViT-Base Inference]
    E -->|Logits| F[Softmax & Argmax]
    F -->|Class ID| G[CAN Bus / UI Output]
    C -->|No| A

```


### Pipeline Components
**Face Acquisition:** Uses MediaPipe to detect facial landmarks with sub-millisecond latency.

**Dynamic Alignment:** Calculates a bounding box based on landmark min/max coordinates and applies a 20% safety padding to preserve context (chin, forehead) crucial for emotion analysis.

**Feature Extraction:** The aligned ROI is passed to a Vision Transformer (ViT-Base) backbone pre-trained on ImageNet and fine-tuned on FER-2013/CK+.

**Decision Engine:** Outputs a probability distribution over 7 classes; the winning class is transmitted via serial/CAN protocols.

## 💻 Installation

```bash
python main.py
```
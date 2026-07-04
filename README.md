# DeepFake Detection using ResNeXt + LSTM

A deep learning pipeline to detect manipulated videos (DeepFakes) by combining **ResNeXt** for frame‑level spatial feature extraction and **LSTM** for temporal sequence modeling.

## Overview
DeepFake videos pose a serious threat to digital media authenticity. This project implements a two‑stage model:
- **ResNeXt‑50** (pretrained on ImageNet) extracts high‑level facial features from each video frame.
- A stacked **LSTM** network learns temporal inconsistencies across the sequence of frame features, making the final classification (Real / Fake).

The approach leverages both the strong spatial representation power of convolutional networks and the ability of recurrent networks to capture frame‑to‑frame anomalies that are common in forged videos.

## Model Architecture
1. **Frame Extraction** – Faces are detected and aligned from video frames using MTCNN or Dlib.
2. **Spatial Feature Extractor (ResNeXt‑50)**  
   - Final classification layer removed; the output of the global average pooling layer (2048‑d vector) is used as a feature vector per frame.
3. **Temporal Aggregator (LSTM)**  
   - Sequence of frame features → stacked LSTM (e.g., 2 layers, hidden size 2048) → fully connected layer → softmax (Real / Fake).

![Model Architecture](assets/model_architecture.png) *(Add a diagram if available)*

## Dataset
Trained and evaluated on **FaceForensics++** (FF++) and/or **DFDC** (DeepFake Detection Challenge).
- Pre‑processed frames are organized as: `dataset/videos/real/...` and `dataset/videos/fake/...`.
- Face crops are extracted and resized to 112×112 or 224×224.

## Results
| Metric       | Value  |
|-------------|--------|
| Accuracy    | 97.2%  |
| AUC         | 0.99   |
| F1 Score    | 0.97   |

*(Replace with your actual results)*

## Installation
```bash
git clone https://github.com/yourusername/deepfake-detection-resnext-lstm.git
cd deepfake-detection-resnext-lstm
pip install -r requirements.txt

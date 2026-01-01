Task 1 — Landmark Detection (BPD & OFD)
Overview

This task focuses on automatic detection of fetal head biometric landmarks from axial ultrasound images.
The objective is to localize four anatomical points corresponding to:

BPD (Biparietal Diameter) — 2 landmarks

OFD (Occipitofrontal Diameter) — 2 landmarks

A heatmap-based deep learning approach is used to provide robustness against ultrasound noise and annotation uncertainty.

Approach
1. Landmark Representation

Each landmark is represented as a 2D Gaussian heatmap

Avoids direct coordinate regression

Provides stable gradients and spatial interpretability

2. Model Architecture

U-Net backbone

Input: 1-channel grayscale image

Output: 4-channel heatmap prediction (OFD-1, OFD-2, BPD-1, BPD-2)

3. Hypotheses Evaluated

Baseline Heatmap Regression

Single-scale supervision

Data Augmentation

Geometric and intensity augmentation for robustness

Multi-Scale Supervision (Final Model)

Loss computed at full and half resolutions

The multi-scale supervised model was selected as the final approach due to improved spatial consistency.

Folder Structure
task_1_landmark/
│
├── Model_Weights/
│   ├── hypothesis_1_full_saved_model.pth
│   ├── hypothesis_2_full_saved_model.pth
│   └── hypothesis_final_full_saved_model.pth
│
├── Python_Scripts/
│   ├── dataset.py
│   ├── model.py
│   ├── trainer.py
│   └── tester.py
│
├── Report/
│   └── task_1_landmark_report.pdf
│
└── ReadMe.md

Files Description
dataset.py

Loads ultrasound images and CSV annotations

Resizes images to fixed resolution (512×512)

Scales landmark coordinates

Generates Gaussian heatmaps for each landmark

model.py

Implements U-Net architecture

Produces 4 heatmap outputs

trainer.py

Training loop for all hypotheses

Supports baseline and multi-scale supervision

Saves trained model weights

tester.py

Loads trained model

Runs inference on sample images

Visualizes predicted heatmaps overlaid on input images

How to Run
1. Install dependencies
pip install torch torchvision opencv-python albumentations matplotlib pandas

2. Train model
python trainer.py

3. Run inference / visualization
python tester.py

Notes

Training was performed for a limited number of epochs as a proof of concept.

Emphasis is placed on qualitative evaluation and robustness rather than numerical accuracy metrics.

Landmark localization is tolerant to minor annotation noise, reflecting real-world ultrasound variability.

Final Model

The final selected model is:

hypothesis_final_full_saved_model.pth


This model uses multi-scale heatmap supervision for improved robustness and spatial consistency.

Author

Suryansh Tyagi
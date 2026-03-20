# AI-Powered Coral Health Assessment for Philippine Marine Conservation

[![Framework-TensorFlow](https://img.shields.io/badge/Segmentation-TensorFlow%2FKeras-orange)](https://tensorflow.org)
[![Framework-PyTorch](https://img.shields.io/badge/Classification-PyTorch-red)](https://pytorch.org)
[![Location-Philippines](https://img.shields.io/badge/Region-Philippines-blue)](https://github.com/)

Download Model Weights
You can download the trained EfficientNet-B0 weights [here](https://drive.google.com/drive/folders/1QFXplLhk6sdR2nObr21LQ2ZsDFeVrzJR?usp=sharing).

This repository hosts a **two-stage deep learning framework** designed to automate the monitoring of coral reef health. By integrating semantic segmentation and image classification, the system minimizes environmental "noise" (sand, rocks, fish) to provide more accurate health diagnostics compared to single-model approaches.

---

Project Overview

* **Environmental Crisis:** Coral reefs in the Philippines are under severe threat, with nearly 40–50% classified in poor or fair condition.
* **The Gap:** Traditional manual monitoring is labor-intensive, subjective, and difficult to scale.
* **The Solution:** A scalable, objective, and rapid alternative using state-of-the-art **Convolutional Neural Networks (CNNs)**.

---

Pipeline Architecture

The project follows an **Input-Process-Output (IPO)** framework for clear data flow and system validation.

### Stage 1: Segmentation (U-Net)
Isolates coral structures from complex underwater backgrounds using an encoder-decoder structure with skip connections.
* **Performance:** 76.24% pixel-level accuracy.
* **Method:** Custom Mask Generation using color-based segmentation in the **HSV color space**.

### Stage 2: Classification (EfficientNet-B0)
Analyzes the "coral-only" segmented images to categorize health status.
* **Performance:** 88% standalone accuracy; 82% integrated system accuracy.
* **Method:** Transfer Learning using EfficientNet-B0 weights pre-trained on ImageNet.

---

##Technical Stack

| Component | Technology |
| :--- | :--- |
| **Frameworks** | TensorFlow/Keras (Segmentation) & PyTorch (Classification) |
| **Architecture** | U-Net & EfficientNet-B0 |
| **Optimizer** | Adam Optimizer (for both stages) |
| **Loss Functions** | Binary Cross-Entropy & Cross-Entropy Loss |

---

Dataset & Impact

* **Training/Validation:** 923 images (438 healthy, 485 bleached) sourced from Kaggle.
* **Testing:** 50 unseen images used to validate real-world generalization.
* **Conservation Impact:** Designed to help NGOs and government agencies prioritize reef restoration zones and optimize resource allocation.

---

Future Work

To reach higher performance benchmarks, future iterations will focus on:
* Expanding the dataset with more diverse Philippine-specific reef imagery.
* Applying stronger data augmentation (rotation, brightness adjustment) to increase robustness.
* Exploring advanced architectures like **U-Net++** or **DeepLabV3+**.

---

Authors

* **Anna Maria Theresa C. Hermoso**
* **Ian Carl P. Solana**
* **Bea Bianca O. Lastimosa**

*Bachelor of Science in Computer Engineering, Mapúa Malayan Colleges Mindanao*

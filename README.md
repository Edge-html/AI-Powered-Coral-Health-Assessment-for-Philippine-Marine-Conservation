# AI-Powered Coral Health Assessment for Philippine Marine Conservation

This repository hosts a two-stage deep learning framework designed to automate the monitoring of coral reef health. [cite_start]By integrating **semantic segmentation** and **image classification**, the system minimizes environmental "noise" (sand, rocks, fish) to provide more accurate health diagnostics compared to single-model approaches[cite: 566, 589, 591].

## Project Overview
[cite_start]Coral reefs in the Philippines are under severe threat, with nearly 40–50% classified in poor or fair condition[cite: 576]. [cite_start]Traditional manual monitoring is labor-intensive and difficult to scale[cite: 578]. [cite_start]This project offers a scalable, objective, and rapid alternative using state-of-the-art Convolutional Neural Networks (CNNs)[cite: 579, 580].

### Pipeline Architecture
1. [cite_start]**Stage 1: Segmentation (U-Net)** - Isolates coral structures from complex underwater backgrounds using an encoder-decoder structure with skip connections[cite: 667, 671, 672].
   - [cite_start]**Performance:** 76.24% pixel-level accuracy[cite: 702].
2. [cite_start]**Stage 2: Classification (EfficientNet-B0)** - Analyzes the "coral-only" segmented images to categorize health status as either **Healthy** or **Bleached**[cite: 665, 675].
   - **Performance:** 88% standalone accuracy; [cite_start]82% integrated system accuracy[cite: 707, 709].

## Key Features
- [cite_start]**Integrated IPO Framework:** Follows an Input-Process-Output model for clear data flow and system validation[cite: 613, 614].
- [cite_start]**Transfer Learning:** Utilizes EfficientNet-B0 weights pre-trained on ImageNet for high efficiency and performance[cite: 676].
- [cite_start]**Custom Mask Generation:** Employs color-based segmentation in the HSV color space to generate binary masks for U-Net training[cite: 630, 645].
- [cite_start]**Marine Conservation Impact:** Designed to help NGOs and government agencies prioritize reef restoration zones and optimize resource allocation[cite: 599, 600].

## Dataset
- [cite_start]**Training/Validation:** 923 images (438 healthy, 485 bleached) sourced from Kaggle[cite: 627].
- [cite_start]**Testing:** 50 unseen images used to validate real-world generalization[cite: 637, 701].

## Technical Stack
- [cite_start]**Frameworks:** TensorFlow/Keras (Segmentation), PyTorch (Classification)[cite: 642, 649].
- [cite_start]**Optimizer:** Adam optimizer used for both stages to ensure stable convergence[cite: 647, 652].
- [cite_start]**Loss Functions:** Binary Cross-Entropy (U-Net) and Cross-Entropy Loss (EfficientNet-B0)[cite: 674, 679].

## Future Work
To reach higher performance benchmarks, future iterations will focus on:
- [cite_start]Expanding the dataset with more diverse Philippine-specific reef imagery[cite: 571, 736].
- [cite_start]Applying stronger data augmentation (rotation, brightness adjustment) to increase robustness[cite: 737].
- [cite_start]Exploring advanced architectures like **U-Net++** or **DeepLabV3+**[cite: 739].

## Authors
* [cite_start]Anna Maria Theresa C. Hermoso [cite: 563]
* [cite_start]Ian Carl P. Solana [cite: 563]
* [cite_start]Bea Bianca O. Lastimosa [cite: 563]

[cite_start]*Bachelor of Science in Computer Engineering, Mapúa Malayan Colleges Mindanao.* [cite: 563]

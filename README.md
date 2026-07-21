# Proposed RSE-CNN-UAVIDS Model Architecture

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status: Publication Ready](https://img.shields.io/badge/Publication-IEEE%20%2F%20Elsevier%20Ready-green.svg)](#)

Official publication repository containing the architecture specifications, high-resolution publication vector diagrams (SVG/PNG), and an interactive visualization tool for the **RSE-CNN-UAVIDS** (Residual Squeeze-and-Excitation Convolutional Neural Network for Unmanned Aerial Vehicle Intrusion Detection System) model.

---

## 📌 Model Overview

The **RSE-CNN** framework is a lightweight, high-performance deep learning architecture designed specifically for detecting cyber-attacks on Unmanned Aerial Vehicle (UAV) networks using flow-based telemetry data (**UAVIDS** dataset).

### Key Architectural Highlights
1. **Lightweight Feature Extractor**: Utilizes 1D Depthwise-Separable Convolutions to minimize computational complexity and parameter overhead.
2. **Squeeze-and-Excitation (SE) Attention**: Dynamically recalibrates channel-wise feature responses using global average pooling and bottleneck reduction ($r=8$).
3. **Identity Skip Connections**: Prevents gradient degradation across deep residual blocks.
4. **Dual Pooling Fusion**: Concatenates Global Average Pooling (GAP) and Global Max Pooling (GMP) to capture both contextual trends and salient feature peaks.

---

## 📊 Summary of Model Performance

| Metric | 10-Run Mean $\pm$ Standard Deviation |
| :--- | :--- |
| **Accuracy** | **94.05% $\pm$ 0.15%** |
| **Macro F1-Score** | **94.23% $\pm$ 0.16%** |
| **Macro Precision** | **94.63% $\pm$ 0.14%** |
| **Macro Recall** | **94.22% $\pm$ 0.17%** |
| **Matthews Correlation Coefficient (MCC)** | **0.9265 $\pm$ 0.0019** |
| **Macro PR-AUC** | **0.9843 $\pm$ 0.0003** |
| **Total Model Parameters** | **117,609** |

---

## 🖼️ Included Architecture Diagrams

All diagrams are provided in resolution-independent **SVG** vector format for seamless inclusion in LaTeX, IEEE, or Elsevier manuscripts.

| Diagram File | Description |
| :--- | :--- |
| [`diagrams/se_attention.svg`](diagrams/se_attention.svg) | **Squeeze-and-Excitation Module**: Detailed workflow of Global Average Pooling, reduction/expansion FC layers, and channel-wise scaling ($\tilde{U} = s \odot U$). |
| [`diagrams/residual_se_block.svg`](diagrams/residual_se_block.svg) | **Residual-SE Block**: Micro-architecture featuring dual SeparableConv1D layers, Batch Normalization, SE attention, and identity residual addition ($\oplus$). |
| [`diagrams/full_model_architecture.svg`](diagrams/full_model_architecture.svg) | **Full Model Architecture**: End-to-end pipeline from 16×1 input tensor to 5-class Softmax classification (Normal, Blackhole, Flooding, Sybil, Wormhole). |
| [`diagrams/five_stage_pipeline.svg`](diagrams/five_stage_pipeline.svg) | **5-Stage Methodology Pipeline**: Data ingestion, preprocessing, partitioning, RSE-CNN training, and evaluation. |

---

## 🌐 Interactive Web Viewer

An interactive, dark/light themed web viewer is included for previewing and downloading high-DPI publication graphics.

### How to Use:
1. Open `interactive_viewer.html` (or `index.html`) in any modern web browser.
2. Toggle between **Dark / Light Mode**.
3. Select any diagram from the sidebar to inspect details.
4. Click **"Download High-DPI PNG"** or **"Download SVG"** to export crisp 300+ DPI images for paper submission.

---

## 📂 Repository Structure

```text
├── diagrams/
│   ├── se_attention.svg              # SE Attention Mechanism Diagram
│   ├── residual_se_block.svg         # Residual-SE Block Inset
│   ├── full_model_architecture.svg   # Complete Model Pipeline
│   └── five_stage_pipeline.svg       # End-to-End Methodology Flow
├── interactive_viewer.html           # Publication Diagram Viewer
├── RSE-CNN-UAVIDS_Architecture_Spec.md # Complete Model Specification Document
└── README.md                         # Repository Documentation
```

---

## 📝 Citation

If you find this model architecture or repository helpful in your research, please cite our work:

```bibtex
@article{rse_cnn_uavids_2026,
  title={Residual Squeeze-and-Excitation Convolutional Neural Network for UAV Network Intrusion Detection},
  author={Author Names},
  journal={IEEE / Elsevier Publication},
  year={2026}
}
```

---

## 📄 License

This repository is licensed under the [MIT License](LICENSE).

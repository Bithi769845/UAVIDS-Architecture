# RSE-CNN-UAVIDS: Architecture Specification
### (Residual Squeeze-and-Excitation 1D-CNN for UAV Intrusion Detection System)

> Extracted directly from `RSE_CNN_UAVIDS_UAVIDS_2025_Dataset_latest.ipynb`.
> Use this file as the single source of truth when generating architecture diagrams
> (like the 4 reference images) — every number below is pulled from actual code/cell outputs,
> not guessed.

---

## ⚠️ Correction vs. reference images
Your 4 reference images show **Input = 22 × 1**. The actual notebook output says:
```
Raw feature shape (identifiers removed): (122171, 16)
Final X_train shape for 1D CNN: (97736, 16, 1)
Final X_test shape for 1D CNN:  (24435, 16, 1)
```
→ **Input is actually `16 × 1`, not `22 × 1`.** All numbers below use the correct `16`.
Total labelled samples = **122,171** (this part of the old image was correct: 97,736 train / 24,435 test = 80/20 split).

---

## Stage 1 — Dataset
| Item | Value |
|---|---|
| Dataset name | UAVIDS-2025 |
| Total labelled UAV network flows | 122,171 |
| Classes (5) | Normal Traffic, Blackhole Attack, Flooding Attack, Sybil Attack, Wormhole Attack |
| Raw feature count (after dropping identifiers) | 16 |
| Dropped identifier columns | `FlowID`, `SrcAddr`, `DstAddr`, `SrcPort`, `DstPort`, `Protocol` |

## Stage 2 — Data Preparation
1. Replace `inf` / `-inf` → `NaN`
2. Drop rows with `NaN`
3. Drop duplicate rows (**before** split, to prevent train–test leakage)
4. Label-encode the 5 classes (`LabelEncoder`)
5. **Split BEFORE any statistics** (critical leakage fix): `train_test_split(test_size=0.2, stratify=y, random_state=42)`
6. Impute missing values using **train-set medians only** (applied to both train & test)
7. Fit `StandardScaler` **only on training data**, transform both sets (Z-score standardization)
8. Reshape to tensor form: `(samples, 16, 1)` for 1D-CNN input

## Stage 3 — Data Partitioning
| Split | Samples | Shape |
|---|---|---|
| Training | 97,736 (80%) | (97736, 16, 1) |
| Testing | 24,435 (20%) | (24435, 16, 1) |
| Split type | Stratified, `random_state=42` |

---

## Stage 4 — Proposed Model: RSE-CNN-UAVIDS

### 4.1 Squeeze-and-Excitation (SE) Block — `se_block_1d()`
Channel attention sub-module used inside every residual block.

```
Input U ∈ R^(L×C)
  │
  ▼
Squeeze: Global Average Pooling  →  z_c = (1/L) Σ u_c(i)      [z ∈ R^(1×C)]
  │
  ▼
Excitation:
  FC (C/r) + ReLU     (r = reduction = 8; min width clamped to 8)
  │
  ▼
  FC (C) + Sigmoid     →  s ∈ R^(1×C)     (attention weights)
  │
  ▼
Channel-wise Scaling:  Ũ = s ⊙ U   (elementwise multiply back onto original input)
```
Formula: `s = σ(W₂ · δ(W₁ · z))`, where `δ` = ReLU, `σ` = Sigmoid, reduction ratio `r = 8`.

### 4.2 Residual Depthwise-Separable Block + SE — `residual_sep_block()`
This is the repeating building block (used 3× in the full model).

```
Input X
  │
  ├───────────────────────────────────────────┐  (identity shortcut)
  │                                            │
  ▼                                            │
SeparableConv1D (filters=F, kernel=3, padding=same, ReLU, L2=1e-5)
  │
  ▼
BatchNormalization
  │
  ▼
SeparableConv1D (filters=F, kernel=3, padding=same, ReLU, L2=1e-5)
  │
  ▼
BatchNormalization
  │
  ▼
SE Attention Block (reduction=8)          [see 4.1]
  │                                            │
  │   if input_channels != F:                  │
  │   shortcut = Conv1D(F, kernel=1)(shortcut) ◄┘
  │
  ▼
Add( shortcut, x )     — Residual Addition
  │
  ▼
ReLU Activation
  │
  ▼
Dropout(rate = p)
  │
  ▼
Output Y
```
Formula: `Y = ReLU( F_SE(X) + S(X) )`
- `F_SE(X)` = the SepConv→BN→SepConv→BN→SE transformation above
- `S(X)` = shortcut (identity, or 1×1 Conv1D projection if channel counts differ)

### 4.3 Full Model — `build_proposed_model()`

```
Input Tensor (16 × 1)
  │
  ▼
Convolutional Stem
  Conv1D(64 filters, kernel=3, padding=same, ReLU, L2=1e-5)
  BatchNormalization
  │
  ▼
┌─────────────────────────────────────────────────────────┐
│ Residual-SE Block 1   →  filters=64,  dropout=0.10       │
└─────────────────────────────────────────────────────────┘
  │  (identity skip connection wraps each block internally)
  ▼
┌─────────────────────────────────────────────────────────┐
│ Residual-SE Block 2   →  filters=96,  dropout=0.15       │
└─────────────────────────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────────────────────────┐
│ Residual-SE Block 3   →  filters=128, dropout=0.15       │
└─────────────────────────────────────────────────────────┘
  │
  ▼
Dual Pooling Fusion
  Global Average Pooling (GAP)  ┐
  Global Max Pooling (GMP)      ┴─► Concatenate(GAP, GMP)
  │
  ▼
Classification Head
  Dense(128, ReLU, L2=1e-5)
  BatchNormalization
  Dropout(0.20)
  │
  ▼
Dense(5, Softmax)  →  Output classes:
  Normal Traffic | Blackhole Attack | Flooding Attack | Sybil Attack | Wormhole Attack
```

Key equations:
- Dual pooling fusion: `F = Concat( GAP(X), GMP(X) )`
- Softmax classification: `P(yᵢ) = e^zᵢ / Σⱼ e^zⱼ`  (j = 1..5)

### 4.4 Compile / Training Configuration
| Setting | Value |
|---|---|
| Optimizer | AdamW (lr = 0.0005, weight_decay = 1e-5) |
| Loss | Sparse Categorical Crossentropy |
| Batch size | 256 |
| Max epochs | 50 |
| EarlyStopping | monitor=val_loss, patience=10, restore_best_weights=True |
| ReduceLROnPlateau | monitor=val_loss, factor=0.5, patience=5, min_lr=1e-6 |
| Validation split | 0.2 (from training set) |
| Independent runs | 10 (for statistical robustness) |
| Seed | 42 (+ run index for baselines) |

---

## Stage 5 — Training, Testing & Performance Analysis

### Empirical results (mean ± SD over 10 runs)
| Metric | Value |
|---|---|
| Accuracy | 94.05% ± 0.15% |
| Macro F1-Score | 94.23% ± 0.16% |
| Macro Precision | 94.63% ± 0.14% |
| Macro Recall | 94.22% ± 0.17% |
| MCC | 0.9265 ± 0.0019 |
| PR-AUC (Macro) | 0.9843 ± 0.0003 |
| Avg. training time | 2713.20 sec |

### Per-class report (final run)
| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Blackhole Attack | 0.9713 | 0.8301 | 0.8952 | 5222 |
| Flooding Attack | 0.9746 | 0.9536 | 0.9640 | 3945 |
| Normal Traffic | 0.9784 | 0.9866 | 0.9825 | 5235 |
| Sybil Attack | 0.9671 | 0.9840 | 0.9755 | 4816 |
| Wormhole Attack | 0.8360 | 0.9507 | 0.8897 | 5217 |

### Evaluation metrics tracked
Accuracy, Precision, Recall, F1-Score, MCC, Cohen's Kappa, Log Loss, ROC-AUC, PR-AUC

### Ablation study (Table 8)
| Configuration | Accuracy | Macro F1 | PR-AUC |
|---|---|---|---|
| Base Architecture (W/o SE & Residual) | 91.12% | 91.17% | 0.9711 |
| Proposed + Only Residual Connections | 89.10% | 89.06% | 0.9731 |
| Proposed + Only SE Attention Blocks | 81.28% | 80.32% | 0.9199 |
| Full Proposed Framework | 91.76%* | 91.98%* | 0.9766 |

*(Note: ablation-run numbers differ slightly from the main 10-run report (94.06%) since the ablation cell uses a single run, not the averaged 10-run result.)*

### Baseline comparison (10-run mean)
| Model | Accuracy | F1 | Params | Size (MB) | Latency (ms/sample) |
|---|---|---|---|---|---|
| CNN | 92.20% | 92.32% | 33,541 | 0.16 | 10.01 |
| LSTM | 92.18% | 92.23% | 17,221 | 0.08 | 75.55 |
| GRU | 92.72% | 92.82% | 13,189 | 0.07 | 97.50 |
| BiLSTM | 92.53% | 92.65% | 34,437 | 0.16 | 159.70 |
| CNN-LSTM | 92.92% | 93.03% | 33,605 | 0.15 | 46.54 |
| Transformer | 34.24% | 25.71% | 459 | 0.03 | 10.92 |
| MobileNet-1D | 89.14% | 89.15% | 2,661 | 0.03 | 8.14 |
| EfficientNet-1D | 89.81% | 89.83% | 5,717 | 0.05 | 10.58 |
| XGBoost | 94.84% | 95.04% | — (tree) | 1.22 | 3.52 |
| **Proposed (RSE-CNN-UAVIDS)** | **94.06%** | **94.24%** | 117,609 | 1.54 | 63.28 |

---

## Diagram set to regenerate (matching your 4 reference images)
1. **SE Attention Mechanism** — flow diagram of §4.1 (Squeeze → Excitation → Scale), same style as image 1, formulas included.
2. **Residual-SE Block internals** — detailed block diagram of §4.2, same style as image 2 (dual SepConv+BN branches, SE module, identity/1×1-conv shortcut, Add→ReLU→Dropout), boxed legend at bottom with `Y = ReLU(F_SE(X) + S(X))`.
3. **Full RSE-CNN-UAVIDS model** — end-to-end diagram of §4.3, same style as image 3 (Input Processing → 3× Residual-SE blocks with skip connections → Dual Pooling Fusion → Classification Head → 5-class output), **input labelled 16 × 1** (not 22×1).
4. **5-Stage pipeline overview** — same style as image 4 (Stage 1 Dataset → Stage 2 Data Prep → Stage 3 Partitioning → Stage 4 Proposed Model → Stage 5 Training/Testing/Metrics), with **122,171 flows, 16 features, 80/20 stratified split**.

# Heart Sound Model Training - Three Phases Evolution Document

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Three Phases Architecture](#2-three-phases-architecture)
3. [Phase 1: Whisper-Based Murmur Classification](#3-phase-1-whisper-based-murmur-classification)
4. [Phase 2: QuartzNet Encoder + SimCLR SSL](#4-phase-2-quartznet-encoder--simclr-ssl)
5. [Phase 3: QuartzNet Encoder + Barlow Twins SSL](#5-phase-3-quartznet-encoder--barlow-twins-ssl)
6. [Architecture Comparison & Evolution](#6-architecture-comparison--evolution)
7. [Data Pipeline & Dataset Management](#7-data-pipeline--dataset-management)
8. [Training Strategies & Loss Functions](#8-training-strategies--loss-functions)
9. [Implementation Details & Key Files](#9-implementation-details--key-files)
10. [Performance Metrics & Evaluation](#10-performance-metrics--evaluation)

---

## 1. Project Overview

**Project Name:** Heart Sound (HS) Model - Cardiac Murmur Detection & Representation Learning

**Objective:** Develop a robust cardiac murmur classification system through a three-phase iterative training approach, progressing from supervised learning with pre-trained models to self-supervised representation learning.

**Dataset Structure:**
```
HS_DS/
├── BMD-training/              # Biometrics Murdoch Dataset
├── Circor-training/           # Circor Dataset
├── CMDS-training/             # PhysioNet CMDS
├── Pascal-training/           # PASCAL Dataset
└── Yasean-training/           # Yasean Dataset
```

**Audio Specifications:**
- **Sample Rate:** 2000 Hz (consistent across all phases)
- **Duration:** Variable (1-60 seconds), normalized to fixed windows
- **Format:** WAV (mono)
- **Total Datasets:** 5 combined sources

---

## 2. Three Phases Architecture

### 2.1 Phase Evolution Timeline

```
┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 1: Supervised Learning (Whisper-Based Classification)        │
│ ────────────────────────────────────────────────────────────────── │
│ • Pre-trained Whisper encoder (frozen)                             │
│ • Task: Binary murmur classification                               │
│ • Learning: Supervised with labeled data                           │
│ • Loss: Focal Loss for class imbalance                             │
│ • Output: Murmur classifier model                                  │
│ • Key File: hs_train.py                                            │
└─────────────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 2: Self-Supervised Learning (QuartzNet + SimCLR)             │
│ ────────────────────────────────────────────────────────────────── │
│ • Custom QuartzNet encoder (trainable)                             │
│ • Task: Learn generic PCG representations                          │
│ • Learning: Self-supervised via contrastive learning (SimCLR)      │
│ • Loss: NT-Xent (Normalized Temperature-scaled Cross Entropy)      │
│ • Output: Pretrained encoder for downstream tasks                  │
│ • Key Files: ssl_hs_train.py, simclr_model.py                    │
└─────────────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────────┐
│ PHASE 3: Advanced SSL (QuartzNet + Barlow Twins)                   │
│ ────────────────────────────────────────────────────────────────── │
│ • Enhanced QuartzNet encoder (same architecture, better training)  │
│ • Task: Learn decorrelated PCG representations                     │
│ • Learning: Self-supervised via redundancy reduction (Barlow Twins)│
│ • Loss: Barlow Twins (cross-correlation decorrelation)             │
│ • Output: Improved pretrained encoder                              │
│ • Key Files: ssl_hs_train_2.py, barlowtwins_model.py             │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 Interconnection & Dependency Chain

```
Downstream Task (Murmur Classification)
        ↑
        │
    ┌───┴──────────────────────────────────────────┐
    │                                               │
    │  Uses either:                                 │
    │                                               │
    ├─→ Phase 1: Whisper Encoder (Frozen)          │
    │             + Custom Classifier Head         │
    │             (Direct Supervised)               │
    │                                               │
    ├─→ Phase 2: QuartzNet Encoder (SimCLR)        │
    │             + Fine-tuned Classifier          │
    │             (Transfer Learning)               │
    │                                               │
    └─→ Phase 3: QuartzNet Encoder (Barlow Twins) │
                + Fine-tuned Classifier           │
                (Transfer Learning - Best)         │

Architecture Relationships:
- Phase 1 Encoder ≠ Phase 2/3 Encoder (Different architectures)
- Phase 2 Encoder = Phase 3 Encoder (Same, but trained differently)
- Phase 3 ≈ Phase 2 Improved (Same encoder, better SSL algorithm)
```

---

## 3. Phase 1: Whisper-Based Murmur Classification

### 3.1 Architecture Overview

**Training Script:** `hs_train.py`
**Model Class:** `MurmurModel` (in `models/murmur_model_base.py` and `murmur_model_small.py`)

#### 3.1.1 Complete Architecture Pipeline

```
Input: Raw Audio Waveform
       Shape: (batch_size, time_samples) e.g., (8, 8000) for 4-second clips
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    MelSpectrogram Extraction               │
        │ • n_fft: 400                               │
        │ • hop_length: 80                           │
        │ • n_mels: 80 channels                      │
        │ • f_min: 20 Hz, f_max: 800 Hz              │
        │ Output: (batch, 80, time_frames)           │
        │ Time_frames = ((time_samples - 400) / 80) │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    Whisper Encoder (Frozen)                │
        │ • Model: openai/whisper-small or -base     │
        │ • Output dim: 768 (hidden_size)            │
        │ • Parameters: NOT trainable (frozen)       │
        │ • Role: Extract high-level audio features  │
        │ Output: (batch, time_frames, 768)          │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    BiLSTM Layer                            │
        │ • hidden_size: 384 (768 // 2)              │
        │ • num_layers: 1                            │
        │ • bidirectional: True                      │
        │ • dropout: 0.0                             │
        │ Output: (batch, time_frames, 768)          │
        │ Purpose: Capture temporal patterns         │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    LayerNorm (Post-LSTM Normalization)     │
        │ Output: (batch, time_frames, 768)          │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │  TransformerEncoder (Temporal Modeling)    │
        │ • num_layers: 2                            │
        │ • num_heads: 4                             │
        │ • d_model: 768 (hidden_size)               │
        │ • dim_feedforward: 1536 (hidden × 2)       │
        │ • activation: GELU                         │
        │ • dropout: 0.1                             │
        │ Output: (batch, time_frames, 768)          │
        │ Purpose: Learn long-range dependencies     │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │  Frame Masking (Optional)                  │
        │ Purpose: Ignore silent/padding frames      │
        │ Mask applied where mel_spec.sum(axis=1)==0 │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │  Dual Attention Pooling                    │
        │ • V_proj: Linear(768 → 768) + tanh        │
        │ • U_proj: Linear(768 → 768) + sigmoid     │
        │ • w: Linear(768 → 1)                       │
        │ • Attention: w * V * U                     │
        │ → Weighted temporal pooling                │
        │ Output: (batch, 768)                       │
        │ Purpose: Aggregate frame-level features    │
        └────────────────────────────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    Classification Head                     │
        │ Layer 1: LayerNorm(768)                    │
        │ Layer 2: Linear(768 → 256) + GELU          │
        │ Layer 3: Dropout(0.3)                      │
        │ Layer 4: Linear(256 → 2)                   │
        │ Output: (batch, 2) logits for 2 classes    │
        │ Classes: [Normal, Murmur Present]          │
        └────────────────────────────────────────────┘
                             │
                             ▼
              Binary Classification Output
              (softmax applied during inference)
```

#### 3.1.2 Key Components Details

**MelSpectrogram:**
- Transforms raw audio → time-frequency representation
- Aligns with Whisper's expected input preprocessing
- Window size: 400 samples (0.2s at 2000 Hz)
- Hop size: 80 samples (0.04s)
- Mel scale emphasizes perceptually relevant frequencies

**Whisper Encoder States:**
- WhisperModel from OpenAI's speech-text model
- Already trained on 680k hours of multilingual audio
- Frozen weights (no gradient updates) → faster training, lower memory
- Pre-trained generalization reduces overfitting risk

**BiLSTM Purpose:**
- Captures bidirectional temporal context
- Each timestep sees past and future information
- Output maintains temporal sequence (not pooled)

**Transformer Encoder:**
- 2-layer self-attention mechanism
- Multi-head attention (4 heads) learns different feature relationships
- Feedforward network adds non-linearity
- Better at long-range dependencies than LSTM alone

**Dual Attention Pooling:**
- V (tanh): Soft selection of important features
- U (sigmoid): Gating mechanism
- w: Scalar attention weights per frame
- Result: Single vector (batch, 768) for classification

### 3.2 Training Configuration

**File:** `config.py`

```python
SAMPLE_RATE = 2000          # Hz
BATCH_SIZE = 8              # Samples per batch
window_sec = 4              # 4-second windows
stride_sec = 2              # 50% overlap for multi-window extraction
DEVICE = "cuda"             # GPU acceleration
```

**Training Parameters:**

```python
EPOCHS = 50                 # Maximum epochs
BATCH_SIZE = 8              # GPU-friendly batch size
LEARNING_RATE = 1e-4        # Initial LR
OPTIMIZER = "AdamW"         # Adaptive learning
WEIGHT_DECAY = 1e-4         # L2 regularization

# Learning Rate Scheduler
SCHEDULER = "ReduceLROnPlateau"
factor = 0.5                # LR × 0.5 when plateau
patience = 2                # Wait 2 epochs before reducing

# Early Stopping
PATIENCE = 8                # Stop after 8 epochs no improvement
MIN_EPOCHS = 15             # Train at least 15 epochs
MIN_DELTA = 0.002           # Minimum improvement threshold

# Gradient Clipping
MAX_GRAD_NORM = 1.0         # Prevent gradient explosion
```

### 3.3 Loss Function: Focal Loss

**File:** `losses/focal_loss.py`

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        self.alpha = alpha      # [alpha_neg, alpha_pos]
        self.gamma = gamma      # Focusing parameter
    
    def forward(self, logits, targets):
        # CE + (1 - pt)^gamma weighting
        # gamma > 0: downweight easy examples
        # gamma = 2: ×4 loss multiplier for hard examples
```

**Motivation:**
- Standard cross-entropy treats easy and hard examples equally
- Focal loss down-weights easy negatives, focuses on hard positives
- Critical for imbalanced heart sound datasets (fewer murmurs)

**Alpha Weighting:**
- Computed from train label distribution
- Example: `alpha = [0.7, 1.3]` if 30% positive class
- Compensates class imbalance at loss level

### 3.4 Data Pipeline

**Dataset Class:** `MurmurDataset` (in `data/dataset_builder.py`)

**Input Processing:**
```
Raw Audio File (.wav)
    ↓ Load with torchaudio
    ↓ Resample to 2000 Hz if needed
    ↓ Convert to mono (mean of channels)
    ↓ RMS Normalization: wav / rms
    ↓ Window extraction (4-second windows, 2-second stride)
    ↓ Pad/crop to fixed length
    ↓ Augmentation (optional)
    → Output: (1, 8000) tensor per window
```

**Multi-Window Strategy:**
- Long recordings → extract multiple 4-second windows
- max_windows = 2: Up to 2 windows per recording
- Voting/averaging during inference

**Class Balancing:**
```python
# Effective weight = class_weight × duration_weight
duration_weight = {
    "short":    0.3,   # < 3 seconds
    "medium":   0.7,   # 3-6 seconds
    "long":     1.0    # > 6 seconds
}

WeightedRandomSampler(weights, ...)  # Balanced batches
```

### 3.5 Training Loop & Checkpointing

**Key Training Logic (from hs_train.py):**

```python
# Top-K Checkpoint Strategy
for epoch in range(EPOCHS):
    train_loss = train_one_epoch()
    val_loss, bal_acc = validate()
    
    # Smoothed metric (3-epoch rolling average)
    smoothed_acc = rolling_mean([bal_acc_t-2, bal_acc_t-1, bal_acc_t])
    
    # Top-K best model tracking
    if bal_acc > best_acc:
        best_acc = bal_acc
        save_best_model()
    
    # Check early stopping condition
    if epochs_without_improvement > PATIENCE:
        break
    
    # CSV logging per epoch
    log_to_csv(epoch, train_loss, val_loss, bal_acc, smoothed_acc, lr)
```

**Checkpoint Files:**
- `murmur_server_checkpoint_final.pt` - Latest/resumable
- `murmur_server_best_model_final.pt` - Best by validation metric
- `murmur_server_final_model.pt` - Final epoch model
- `murmur_model_final.onnx` - ONNX export for deployment
- `training_log.csv` - Epoch-by-epoch metrics

### 3.6 Evaluation Metrics

**Computed During Validation:**

```python
Metrics = {
    "balanced_accuracy": (sensitivity + specificity) / 2,
    "f1_score": 2 * (precision × recall) / (precision + recall),
    "roc_auc": Area under ROC curve,
    "confusion_matrix": [[TN, FP], [FN, TP]],
    "brier_score": Mean((y_true - y_prob)^2),
    "precision": TP / (TP + FP),
    "recall": TP / (TP + FN),
    "sensitivity @ specificity=0.85": TPR at 85% specificity
}

# Threshold search for optimal decision boundary
best_threshold = argmax_t(F1_score at threshold=t)
```

### 3.7 Phase 1 Strengths & Limitations

**Strengths:**
✅ Leverages pre-trained Whisper (680k hours of audio)
✅ Fast training (encoder frozen, only classifier trains)
✅ Excellent for supervised tasks with limited labeled data
✅ Well-established architecture, interpretable

**Limitations:**
❌ Whisper optimized for speech, not cardiac sounds
❌ Frozen encoder → cannot adapt to murmur-specific patterns
❌ Requires large labeled dataset for good performance
❌ Cannot leverage unlabeled heart sound data

---

## 4. Phase 2: QuartzNet Encoder + SimCLR SSL

### 4.1 Motivation & Design Rationale

**Why Build Custom Encoder?**
- Whisper is speech-centric; heart sounds have unique characteristics:
  - Narrower frequency range (20-800 Hz)
  - Periodic patterns (S1/S2 heart beats)
  - No semantic meaning (unlike speech)
- Custom 1D-CNN (QuartzNet) optimized specifically for PCG

**Why Self-Supervised Learning?**
- Unlabeled heart sound data is abundant
- Labeled murmur annotations are expensive
- SSL learns general representations without labels
- Transfer to downstream tasks (murmur classification) via fine-tuning

**Why SimCLR?**
- Contrastive learning: maximize agreement between augmented views
- Simple yet effective (NT-Xent loss)
- Works well with 1D temporal audio

### 4.2 QuartzNet Encoder Architecture

**File:** `models/quartznet_encoder.py`

#### 4.2.1 Architecture Overview

```
Input: Audio waveform
       Shape: (batch, 1, time_samples) e.g., (16, 1, 30000)
                             │
                             ▼
        ┌─────────────────────────────────────────────────────────┐
        │           STEM: Initial Downsampling                    │
        │  Conv1d(1 → 64, k=51, stride=2, padding=25)            │
        │  BatchNorm1d(64)                                        │
        │  ReLU                                                   │
        │  Output: (batch, 64, 15000)                             │
        │  Purpose: Aggressive initial downsampling               │
        └─────────────────────────────────────────────────────────┘
                             │
                             ▼
        ┌─────────────────────────────────────────────────────────┐
        │         QUARTZ BLOCKS (Main Feature Extractor)          │
        │                                                         │
        │ Block 1: 64 → 128, k=101, R=3                          │
        │          (3 depthwise-separable convolutions)           │
        │                                                         │
        │ Block 2: 128 → 256, k=151, R=3                         │
        │          (Progressive depth increase)                   │
        │                                                         │
        │ Block 3: 256 → 384, k=151, R=3                         │
        │          (Increasing receptive field)                   │
        │                                                         │
        │ Block 4: 384 → 512, k=201, R=3                         │
        │          (Large kernel for long-range)                  │
        │                                                         │
        │ Block 5: 512 → 512, k=201, R=3                         │
        │          (Bottleneck refinement)                        │
        │                                                         │
        │ Output: (batch, 512, ~1600)                             │
        │ Kernel progression: 101→151→151→201→201                │
        └─────────────────────────────────────────────────────────┘
                             │
                             ▼
        ┌─────────────────────────────────────────────────────────┐
        │       CONTEXT AGGREGATION (Receptive Field Expansion)   │
        │  Conv1d(512 → 512, k=201, padding=100)                 │
        │  BatchNorm1d(512)                                       │
        │  ReLU                                                   │
        │  Output: (batch, 512, ~1600)                            │
        │  Purpose: Wider context, dilated receptive field        │
        └─────────────────────────────────────────────────────────┘
                             │
                             ▼
        ┌─────────────────────────────────────────────────────────┐
        │       GLOBAL AVERAGE POOLING                            │
        │  Output: (batch, 512)                                   │
        │  Purpose: Reduce temporal dimension to single vector    │
        └─────────────────────────────────────────────────────────┘
                             │
                             ▼
        ┌─────────────────────────────────────────────────────────┐
        │       PROJECTION / EMBEDDING LAYER                      │
        │  Linear(512 → 128)                                      │
        │  Output: (batch, 128)                                   │
        │  Purpose: Compact representation for downstream tasks   │
        └─────────────────────────────────────────────────────────┘
                        Encoder Output
                   (128-dim embedding)
```

#### 4.2.2 QuartzBlock Details

**File:** `models/quartznet_blocks.py`

**QuartzBlock Structure:**
```python
class QuartzBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, R=3):
        # R iterations of depthwise-separable convolutions
        self.blocks = nn.Sequential(
            *[TimeChannelSeparableConv(
                in_ch if i == 0 else out_ch,
                out_ch,
                kernel_size,
                ...
            ) for i in range(R)]
        )
        self.residual = ... # Skip connection if dims match

    def forward(self, x):
        return self.blocks(x) + (x if skip else 0)
```

**Depthwise-Separable Convolution:**
```
Depthwise Conv: (in_ch, in_ch, k) with groups=in_ch
    ↓ Per-channel filtering
Pointwise Conv: (in_ch, out_ch, k=1)
    ↓ Cross-channel mixing
BatchNorm → ReLU
```
- **Benefit:** 9× fewer parameters than standard conv
- **Trade-off:** Slightly less expressive, but more efficient

### 4.3 SimCLR Model & Loss

**File:** `models/simclr_model.py`

```python
class SimCLRModel(nn.Module):
    def __init__(self, encoder):
        self.encoder = encoder          # QuartzNet (training)
        self.projector = ProjectionHead()  # MLP head (training only)
    
    def forward(self, x, return_features=False):
        h = self.encoder(x)             # (batch, 128)
        z = self.projector(h)           # (batch, proj_dim)
        z = F.normalize(z, dim=1)       # Unit norm
        if return_features:
            return h, z                 # Both encoder & projection
        return z                        # Just projection
```

**NT-Xent Loss (File: `losses/nt_xent.py`):**

The loss maximizes agreement between augmented views:
- Positive pairs (same audio): high similarity
- Negative pairs (different audios): low similarity
- Temperature τ=0.1 controls softness

### 4.4 Data Augmentation

**File:** `data/gpu_augmentation.py`

**GPUPCGAugment Techniques:**
1. Baseline wander (0.1-0.5 Hz)
2. Phase inversion (50% probability)
3. Gaussian noise (SNR-based)
4. Time shifting (±20%)
5. Time masking (0-20%)

All computed on GPU for efficiency.

### 4.5 SSL Training Configuration

```python
BATCH_SIZE = 16
EPOCHS = 100
LR = 2e-4
PATIENCE = 7
TEMPERATURE = 0.1
WINDOW_SEC = 1.0
SAMPLE_RATE = 2000
```

### 4.6 Phase 2 Strengths & Limitations

**Strengths:**
✅ Custom encoder optimized for PCG
✅ Leverages unlabeled data (SSL)
✅ Learned representations transferable to murmur classification
✅ Computationally efficient (1D-CNN with depthwise-sep)

**Limitations:**
❌ SimCLR requires large batch sizes (16-256)
❌ Hard negatives may overwhelm learning
❌ Prone to mode-collapse
❌ Hyperparameter sensitive

---

## 5. Phase 3: QuartzNet Encoder + Barlow Twins SSL

### 5.1 Motivation & Improvements Over Phase 2

**Barlow Twins Advantages:**

| Aspect | SimCLR (Phase 2) | Barlow Twins (Phase 3) |
|--------|-----------------|----------------------|
| Learning Signal | Contrastive (negative pairs) | Redundancy reduction |
| Batch Dependency | High (needs large batches) | Low (batch-size independent) |
| Projector Dimension | 64D (small) | 2048D (high-dimensional) |
| Feature Correlation | Spread across space | Decorrelated across features |
| Training Stability | Prone to collapse | More stable |

**Why Barlow Twins Better?**
1. No negative pairs needed → works with small batch sizes
2. Explicit decorrelation → learns diverse features
3. Simpler objective → intuitive correlation matrix structure
4. Better scaling → doesn't require tuning batch size

### 5.2 Barlow Twins Model

**File:** `models/barlowtwins_model.py`

```python
class BarlowTwins(nn.Module):
    def __init__(self, encoder=None):
        self.encoder = QuartzNetEncoder()  # Same as Phase 2
        self.projector = BarlowTwinsProjector()  # 2048D
    
    def forward(self, x1, x2=None):
        if x2 is not None:
            # Pretraining: Two augmented views
            z1 = self.projector(self.encoder(x1))
            z2 = self.projector(self.encoder(x2))
            return z1, z2
        else:
            # Inference: Encoder only
            return self.encoder(x1)
```

### 5.3 Barlow Twins Loss Function

**File:** `losses/barlowtwins_loss.py`

```python
class BarlowTwinsLoss(nn.Module):
    def forward(self, z1, z2):
        # 1. Normalize along batch dimension
        z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-8)
        z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-8)
        
        # 2. Compute Cross-Correlation Matrix (2048 × 2048)
        c = (z1_norm.T @ z2_norm) / batch_size
        
        # 3. Loss = Invariance + λ × Redundancy
        on_diag = (diagonal(c) - 1)^2      # Diagonal → 1
        off_diag = off_diagonal(c)^2       # Off-diag → 0
        
        loss = on_diag + λ × off_diag
        return loss
```

**Key Points:**
- Diagonal elements → 1.0 (invariance across views)
- Off-diagonal elements → 0.0 (feature decorrelation)
- λ = 0.0051 balances both terms

### 5.4 Training Configuration (Phase 3)

```python
BATCH_SIZE = 4              # Much smaller than Phase 2!
EPOCHS = 100
LR = 3e-4
PATIENCE = 7
WINDOW_SEC = 15.0           # 15-second windows (30,000 samples)
SAMPLE_RATE = 2000
LAMBD = 0.0051

OPTIMIZER = "AdamW"
SCHEDULER = "CosineAnnealingLR"
```

### 5.5 After Pretraining: Extracting Encoder

```python
# After Phase 3 pretraining
barlow_model = load_checkpoint("barlow_pcg_encoder_best_v4.pt")

# Extract encoder (discard 2048D projector)
encoder = barlow_model.get_backbone()

# Save encoder for downstream tasks
torch.save(encoder.state_dict(), "quartznet_pretrained.pt")
```

### 5.6 Phase 3 Strengths & Advantages

**Strengths:**
✅ Batch-size independent learning
✅ Explicit feature decorrelation
✅ Simpler, more interpretable objective
✅ Better training stability
✅ Proven SOTA in SSL benchmarks
✅ **RECOMMENDED for most scenarios**

---

## 6. Architecture Comparison & Evolution

### 6.1 Full Comparison Table

| Aspect | Phase 1 (Whisper) | Phase 2 (SimCLR) | Phase 3 (Barlow Twins) |
|--------|-------------------|-----------------|----------------------|
| **Encoder** | Whisper (frozen) | QuartzNet | QuartzNet |
| **Trainable** | ❌ No | ✅ Yes | ✅ Yes |
| **Task** | Supervised | SSL | SSL |
| **Loss Function** | Focal Loss | NT-Xent | Barlow Twins |
| **Batch Size** | 8 | ≥16 | ≥4 |
| **Input Window** | 4 seconds | 1 second | 15 seconds |
| **Requires Labels** | Yes | No | No |
| **Output Dimension** | 768 | 128 | 128 |

### 6.2 Use Case Recommendations

**Choose Phase 1 (Whisper) if:**
- Limited computational resources
- Abundant labeled training data (1000+ samples)
- Fast training priority (encoder frozen)
- Simplicity over optimality

**Choose Phase 2 (SimCLR) if:**
- Unlabeled PCG data available
- Large batch capacity (≥16GB GPU memory)
- Comfortable with contrastive learning
- Custom encoder optimization preferred

**Choose Phase 3 (Barlow Twins) if:**
- SOTA self-supervised learning desired
- Limited labeled data
- Batch-size flexibility needed
- Training stability priority
- **RECOMMENDED for most scenarios**

---

## 7. Data Pipeline & Dataset Management

### 7.1 Complete Data Flow

```
Raw WAV Files (Multiple Sources)
├── CIRCOR/
├── CMDS/
├── BMD/
├── PASCAL/
└── Yasean/
    │
    ▼
Dataset Metadata (JSON)
    │
    ▼
Dataset Loader (PyTorch)
    │
    ▼
Training/Val/Test Loaders
    │
    ▼
Data Augmentation (GPU-based)
    │
    ▼
Model Training / Inference
```

### 7.2 Dataset Split Strategy

**Train/Val/Test Split Ratios:**
- Train: 70-80% of labeled data
- Validation: 10% of labeled data
- Test: 10-20% of labeled data

**Stratification:**
- Maintains class distribution
- Balances across dataset sources

---

## 8. Training Strategies & Loss Functions

### 8.1 Loss Function Comparison

| Loss | Phase | Purpose |
|------|-------|---------|
| **Focal Loss** | 1 | Handle class imbalance |
| **NT-Xent** | 2 | Contrastive learning |
| **Barlow Twins** | 3 | Feature decorrelation |

### 8.2 Optimizer Configuration

| Phase | Optimizer | Learning Rate | Weight Decay |
|-------|-----------|---------------|--------------|
| 1 | AdamW | 1e-4 | 1e-4 |
| 2 | AdamW (fused) | 2e-4 | 1e-4 |
| 3 | AdamW (fused) | 3e-4 | 1e-4 |

### 8.3 Scheduler Strategies

| Phase | Scheduler | Config |
|-------|-----------|--------|
| 1 | ReduceLROnPlateau | factor=0.5, patience=2 |
| 2 | CosineAnnealingLR | T_max=100 epochs |
| 3 | CosineAnnealingLR | T_max=100 epochs |

---

## 9. Implementation Details & Key Files

### 9.1 Directory Structure

```
hs_model_dir/
├── models/
│   ├── murmur_model_small.py         ← Phase 1
│   ├── quartznet_encoder.py          ← Phase 2/3
│   ├── quartznet_blocks.py           ← Components
│   ├── simclr_model.py               ← Phase 2
│   └── barlowtwins_model.py          ← Phase 3
│
├── losses/
│   ├── focal_loss.py                 ← Phase 1
│   ├── nt_xent.py                    ← Phase 2
│   └── barlowtwins_loss.py           ← Phase 3
│
├── data/
│   ├── dataset_builder.py            ← Phase 1
│   ├── dataset_loader.py             ← Split management
│   ├── ssl_databuild.py              ← Phase 2/3
│   └── gpu_augmentation.py           ← Phase 2/3
│
├── hs_train.py                       ← Phase 1 training
├── ssl_hs_train.py                   ← Phase 2 training
├── ssl_hs_train_2.py                 ← Phase 3 training
├── hs_train_encoder_ft.py            ← Fine-tuning
│
├── config.py                         ← Configuration
├── metrics.py                        ← Evaluation metrics
│
├── dataset/                          ← Data files
├── hs_model/                         ← Trained models
└── checkpoint/                       ← Resume checkpoints
```

### 9.2 Key Execution Flows

**Phase 1 Training:**
```bash
python hs_train.py
→ Loads pretrained Whisper
→ Trains classification head on labeled data
→ Outputs: murmur_server_best_model_final.pt
```

**Phase 2 SSL Pretraining:**
```bash
python ssl_hs_train.py
→ Initializes QuartzNet encoder
→ Pretrains with SimCLR + NT-Xent loss
→ Outputs: ssl_pcg_encoder_best.pt
```

**Phase 3 SSL Pretraining:**
```bash
python ssl_hs_train_2.py
→ Initializes QuartzNet encoder
→ Pretrains with Barlow Twins loss
→ Outputs: barlow_pcg_encoder_best_v4.pt
```

**Fine-tuning for Downstream Task:**
```bash
python hs_train_encoder_ft.py
→ Loads Phase 2/3 encoder
→ Adds task-specific head
→ Fine-tunes on labeled murmur data
→ Outputs: task-specific model
```

---

## 10. Performance Metrics & Evaluation

### 10.1 Evaluation Metrics

**Binary Classification Metrics:**

- **Balanced Accuracy:** (Sensitivity + Specificity) / 2
- **Sensitivity (Recall):** TP / (TP + FN) - Murmur detection rate
- **Specificity:** TN / (TN + FP) - Normal sound identification
- **F1 Score:** 2 × (Precision × Recall) / (Precision + Recall)
- **ROC AUC:** Area under the ROC curve
- **Confusion Matrix:** [[TN, FP], [FN, TP]]

### 10.2 Threshold Analysis

**Clinical Decision Rule:**
- F1-optimized threshold
- Sensitivity @ Specificity=0.85 (clinical requirement)
- Youden's J statistic: (Sensitivity + Specificity - 1)

### 10.3 Validation Metrics

**Per-Epoch Tracking (CSV Log):**

```csv
epoch, train_loss, val_loss, bal_acc, smoothed_bal_acc, best_bal_acc, learning_rate, wait
0, 0.450321, 0.398742, 0.7123, 0.7123, 0.7123, 1.0e-04, 0
1, 0.390123, 0.356812, 0.7456, 0.7290, 0.7456, 1.0e-04, 0
```

**Key Metrics:**
- **train_loss:** Loss on training batch
- **val_loss:** Loss on validation set
- **bal_acc:** Binary balanced accuracy
- **smoothed_bal_acc:** 3-epoch rolling average
- **best_bal_acc:** Best validation accuracy
- **learning_rate:** Current LR
- **wait:** Epochs without improvement

### 10.4 Test Evaluation Report

Example output:

```
================== TEST EVALUATION REPORT ==================
Model: murmur_server_best_model_final.pt
Date: 2025-04-03
Test Samples: 450

---------- Overall Metrics ----------
Accuracy:              78.23%
Balanced Accuracy:     76.45%
F1 Score:              0.7612
ROC AUC:               0.8234

---------- Class-wise Metrics ----------
Class 0 (Normal):
  Sensitivity:         82.14%
  Specificity:         74.23%

Class 1 (Murmur):
  Sensitivity:         72.45%
  Specificity:         82.14%

---------- Confusion Matrix ----------
                Predicted
Actual    Normal  Murmur
Normal    287     67
Murmur    43      53
```

---

## Summary

This three-phase evolution represents a complete machine learning pipeline:

1. **Phase 1:** Establishes baseline supervised classification using transfer learning
2. **Phase 2:** Demonstrates custom encoder development with self-supervised learning
3. **Phase 3:** Advances SSL with improved training algorithm for better representations

Each phase builds knowledge for cardiac sound understanding, enabling either direct classification or high-quality features for downstream applications.

# HS Model Knowledge Transfer Document

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Architecture Overview](#2-architecture-overview)
3. [Dataset Information](#3-dataset-information)
4. [Training Pipeline](#4-training-pipeline)
5. [Model Architecture Details](#5-model-architecture-details)
6. [Inference Process](#6-inference-process)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Key Configuration Parameters](#8-key-configuration-parameters)
9. [File Structure](#9-file-structure)
10. [Common Tasks Guide](#10-common-tasks-guide)

---

## 1. Project Overview

**Project Name:** Heart Sound Murmur Classification Model (HS Model)

**Purpose:** Binary classification of heart sounds to detect the presence (1) or absence (0) of cardiac murmurs.

**Task Type:** Binary classification (Present/Absent murmur detection)

**Primary Use Cases:**
- Clinical decision support for cardiac auscultation
- Automated screening of heart sound recordings
- Integration with electronic health record systems

---

## 2. Architecture Overview

The model combines multiple deep learning components in a sophisticated pipeline:

```
Input Audio (Raw Waveform)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  MelSpectrogram Feature Extraction                      │
│  - sample_rate: 2000 Hz                                 │
│  - n_fft: 400, hop_length: 80                          │
│  - n_mels: 80, f_min: 20, f_max: 800                    │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  Whisper Encoder (Frozen Pretrained Feature Extractor) │
│  - Model: openai/whisper-small                         │
│  - 768-dimensional hidden states                        │
│  - Parameters: Frozen (not trained)                    │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  Bidirectional LSTM                                     │
│  - Hidden size: 384 (hidden // 2)                       │
│  - 1 layer, bidirectional                               │
│  - LayerNorm after LSTM                                 │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  Temporal Transformer Encoder                          │
│  - 2 layers, 4 attention heads                         │
│  - Feedforward: 1536 (hidden * 2)                      │
│  - GELU activation, 0.1 dropout                        │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  Attention Pooling (Dual-Attention)                     │
│  - V: tanh projection (768 → 768)                       │
│  - U: sigmoid projection (768 → 768)                    │
│  - w: scalar attention (768 → 1)                        │
│  - Weighted sum pooling                                 │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  Classification Head                                    │
│  - LayerNorm → Linear(768→256) → GELU → Dropout(0.3)  │
│  - Linear(256 → 2)                                     │
└─────────────────────────────────────────────────────────┘
        │
        ▼
   Output: Logits (2 classes)
```

---

## 3. Dataset Information

### 3.1 Data Sources
The model is trained on a consolidated dataset from multiple sources:

| Source    | Description                          |
|-----------|--------------------------------------|
| CIRCOR    | Circor training dataset              |
| CMDS      | PhysioNet CMDS dataset               |
| BMD       | Biometrics Murdoch dataset          |
| PASCAL    | PASCAL heart sound dataset           |
| YASEAN    | Yasean heart sound dataset           |

### 3.2 Data Location
- **Audio Directory:** `/home/madhan/cas/hs_model_dir/dataset/HS_wav_dataset_v1`
- **Metadata JSON:** `/home/madhan/cas/hs_model_dir/dataset/meta_map_v1.json`
- **Split JSON:** `/home/madhan/cas/hs_model_dir/dataset/dataset_split_v1.json`

### 3.3 Dataset Split
- **Training:** 80% of data
- **Validation:** 10% of data
- **Test:** 10% of data

The split is stratified by both label (murmur present/absent) and source dataset to ensure balanced representation.

### 3.4 Audio Preprocessing
- Sample Rate: 2000 Hz (resampled during loading if needed)
- Window Duration: 4 seconds
- Stride: 2 seconds (for multi-window extraction)
- Normalization: RMS-based normalization
- Max chunk duration: 15 seconds (longer files are split)

---

## 4. Training Pipeline

### 4.1 Training Flow

```
1. Load dataset splits (train/val/test) from JSON
2. Create PyTorch Datasets with window extraction
3. Apply class balancing (WeightedRandomSampler)
4. Initialize model with Whisper encoder
5. Setup FocalLoss with class weights
6. AdamW optimizer with learning rate 1e-4
7. ReduceLROnPlateau scheduler (factor=0.5, patience=2)
8. Train for max 50 epochs with early stopping
   - patience: 8 epochs
   - min_epochs: 15
   - min_delta: 0.002
9. Gradient clipping: 1.0
10. Save Top-K checkpoints (K=3)
11. Export final model to ONNX format
```

### 4.2 Key Training Details

**Class Balancing:**
- Computed from training labels
- Duration weighting: short recordings (<3s) get weight 0.3, medium (3-6s) get 0.7, long (>6s) get 1.0
- Combined weight = class_weight × duration_factor
- WeightedRandomSampler for balanced batches

**Loss Function:**
- Focal Loss with gamma=2.0
- Alpha weights computed from class distribution: `[1.0, neg/(pos+eps)]`

**Early Stopping:**
- Monitor smoothed balanced accuracy (3-epoch window)
- Patience: 8 epochs without improvement
- Minimum epochs: 15 (cannot stop before this)

**Checkpointing:**
- Top-K best models based on validation balanced accuracy
- Best model saved separately as `murmur_server_best_model_final.pt`
- Final model saved as `murmur_server_final_model.pt`
- Training log saved to `training_log.csv`

### 4.3 Training Output Files
- `murmur_server_checkpoint_final.pt` - Resume checkpoint
- `murmur_server_best_model_final.pt` - Best model by validation
- `murmur_server_final_model.pt` - Final epoch model
- `murmur_model_final.onnx` - ONNX export
- `training_log.csv` - Training metrics per epoch
- `evaluation_server_report_final.txt` - Test evaluation

---

## 5. Model Architecture Details

### 5.1 MurmurModel (murmur_model_small.py)

The model consists of the following components:

**MelSpectrogram Feature Extractor:**
```python
torchaudio.transforms.MelSpectrogram(
    sample_rate=2000,
    n_fft=400,
    hop_length=80,
    n_mels=80,
    f_min=20,
    f_max=800
)
```
- Converts raw waveform to 80-channel mel spectrogram
- Input: (batch, time_samples)
- Output: (batch, 80, time_frames)

**Whisper Encoder (Frozen):**
```python
WhisperModel.from_pretrained("openai/whisper-small").encoder
```
- Pretrained audio encoder from OpenAI Whisper
- Output: 768-dimensional hidden states per frame
- Parameters are frozen (not trained)

**BiLSTM Layer:**
```python
nn.LSTM(input_size=768, hidden_size=384, num_layers=1, 
        batch_first=True, bidirectional=True)
```
- Processes sequence of Whisper features bidirectionally
- Output: 768 dimensions (384 forward + 384 backward)
- LayerNorm applied after LSTM

**Temporal Transformer Encoder:**
```python
nn.TransformerEncoder(
    nn.TransformerEncoderLayer(
        d_model=768, nhead=4, dim_feedforward=1536,
        batch_first=True, activation="gelu", dropout=0.1
    ),
    num_layers=2
)
```
- 2-layer transformer with 4 attention heads
- GELU activation, 0.1 dropout

**Attention Pooling (Dual-Attention):**
```python
A_V = tanh(attn_V(feats))      # shape: (B, T, 768)
A_U = sigmoid(attn_U(feats))   # shape: (B, T, 768)
A = attn_w(A_V * A_U)          # shape: (B, T, 1)
weights = softmax(A, dim=1)     # shape: (B, T, 1)
pooled = sum(weights * feats) # shape: (B, 768)
```
- Combines tanh and sigmoid gating
- Weighted sum pooling across time dimension

**Classification Head:**
```python
nn.Sequential(
    nn.LayerNorm(768),
    nn.Linear(768, 256),
    nn.GELU(),
    nn.Dropout(0.3),
    nn.Linear(256, 2)
)
```
- Projects to 256-dim, applies GELU and dropout
- Final 2-class output (logits)

### 5.2 Frame Masking
- Frame masks generated from mel spectrogram (zero regions)
- Masks propagated through network
- Transformer and attention respect padding masks
- MAX_FRAMES = 3000 (input truncated/padded to this length)

---

## 6. Inference Process

### 6.1 Inference Script (inference.py)

**Step 1: Load Model**
```python
model = MurmurModel().to(device)
checkpoint = torch.load(model_path)
model.load_state_dict(checkpoint['model_state'])
model.eval()
```

**Step 2: Preprocess Audio**
```python
# Load audio, convert to mono, resample to 2000 Hz
wav, sr = torchaudio.load(audio_path)
wav = wav.mean(0)
wav = torchaudio.functional.resample(wav, sr, target_sr)

# RMS normalization
rms = torch.sqrt(torch.mean(wav ** 2) + 1e-8)
wav = wav / rms

# Extract windows (default: 2 windows of 4 seconds each)
window_size = int(window_sec * target_sr)  # 8000 samples
segments = []
for _ in range(num_windows):
    if L < window_size:
        seg = pad(wav, (0, window_size - L))
    else:
        start = randint(0, L - window_size + 1)
        seg = wav[start:start + window_size]
    segments.append(seg)
```

**Step 3: Run Inference**
```python
# Flatten batch and windows
input_tensor = segments.unsqueeze(0)  # (1, num_windows, window_samples)
B, W, T = input_tensor.shape
input_flat = input_tensor.view(B * W, T)  # (num_windows, window_samples)

# Forward pass
logits = model(input_flat)
probs = softmax(logits, dim=1)[:, 1]  # Probability of positive class

# Average across windows
prob_mean = probs.mean().item()
pred = 1 if prob_mean > threshold else 0
```

**Step 4: Output**
```python
{
    "prediction": 0 or 1,
    "probability": float,
    "window_probabilities": [float, ...]
}
```

### 6.2 Inference Usage
```bash
python inference.py /path/to/heart_sound.wav
```

---

## 7. Evaluation Metrics

### 7.1 Standard Metrics
- **Balanced Accuracy:** Mean of per-class accuracy
- **ROC-AUC:** Area under ROC curve
- **F1 Score:** Harmonic mean of precision and recall
- **Brier Score:** Mean squared error of probability predictions

### 7.2 Clinical Metrics
- **Sensitivity @ 85% Specificity:** True positive rate when false positive rate is 15%
- **Sensitivity @ 90% Specificity:** True positive rate when false positive rate is 10%
- **Optimal Threshold:** Threshold that maximizes F1 score

### 7.3 Threshold Selection
```python
# Search for best threshold
for t in np.linspace(0.05, 0.95, 100):
    y_pred = (y_prob > t).astype(int)
    f1 = f1_score(y_true, y_pred)
    if f1 > best_f1:
        best_f1, best_t = f1, t
```

### 7.4 Evaluation Functions
- `validate_murmur_model()` - Validation during training
- `evaluate_model()` - Full test set evaluation with all metrics
- `sensitivity_at_specificity()` - Clinical operating point calculation

---

## 8. Key Configuration Parameters

### 8.1 config.py Parameters
```python
AUDIO_DIR = "/home/madhan/cas/hs_model_dir/dataset/HS_wav_dataset_v1"
META_JSON = "/home/madhan/cas/hs_model_dir/dataset/meta_map_v1.json"
SPLIT_JSON = "/home/madhan/cas/hs_model_dir/dataset/dataset_split_v1.json"

SAMPLE_RATE = 2000
BATCH_SIZE = 32
window_sec = 4
stride_sec = 2

DEVICE = "cuda" if available else "cpu"
```

### 8.2 Model Hyperparameters
| Parameter | Value |
|-----------|-------|
| Mel n_fft | 400 |
| Mel hop_length | 80 |
| Mel n_mels | 80 |
| Mel f_min | 20 |
| Mel f_max | 800 |
| Whisper model | whisper-small |
| BiLSTM hidden | 384 (bidirectional) |
| Transformer layers | 2 |
| Transformer heads | 4 |
| Feedforward dim | 1536 |
| Classifier hidden | 256 |
| Dropout | 0.3 |
| Max frames | 3000 |

### 8.3 Training Hyperparameters
| Parameter | Value |
|-----------|-------|
| Learning rate | 1e-4 |
| Optimizer | AdamW |
| Scheduler | ReduceLROnPlateau |
| Scheduler factor | 0.5 |
| Scheduler patience | 2 |
| Focal loss gamma | 2.0 |
| Max epochs | 50 |
| Early stop patience | 8 |
| Min epochs | 15 |
| Min delta | 0.002 |
| Gradient clip | 1.0 |

---

## 9. File Structure

```
hs_model_dir/
├── config.py                 # Configuration parameters
├── hs_train.py              # Main training script
├── inference.py             # Inference script
├── evaluation.py           # Model evaluation script
├── metrics.py              # Evaluation metrics and functions
├── convert_f16.py          # FP16 model conversion
├── evaluate_fp.py          # FP model evaluation
├── test_duration.py        # Testing utilities
├── python.py               # Python utilities
│
├── data/
│   ├── __init__.py
│   ├── dataset_builder.py  # MurmurDataset class
│   ├── dataset_loader.py   # Split loading functions
│   └── dataset_creation.py # Dataset building from Excel
│
├── models/
│   ├── __init__.py
│   ├── murmur_model_base.py   # Base model (whisper-base)
│   └── murmur_model_small.py   # Production model (whisper-small)
│
├── losses/
│   ├── __init__.py
│   └── focal_loss.py       # Focal loss implementation
│
├── dataset/
│   ├── HS_wav_dataset_v1/  # Audio files
│   ├── meta_map_v1.json    # Metadata mapping
│   └── dataset_split_v1.json # Train/val/test split
│
└── hs_model/               # Output directory
    ├── murmur_server_checkpoint_final.pt
    ├── murmur_server_best_model_final.pt
    ├── murmur_server_final_model.pt
    ├── murmur_model_final.onnx
    ├── training_log.csv
    └── evaluation_server_report_final.txt
```

---

## 10. Common Tasks Guide

### 10.1 Training the Model
```bash
python hs_train.py
```

### 10.2 Running Inference
```bash
python inference.py /path/to/audio.wav
```

### 10.3 Evaluating on Test Set
```python
from evaluation import evaluate_model
from config import *
from data.dataset_loader import get_dataset_by_split
from data.dataset_builder import MurmurDataset
from models.murmur_model_small import MurmurModel

test_meta = get_dataset_by_split("test", SPLIT_JSON)
test_ds = MurmurDataset(AUDIO_DIR, test_meta)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

model = MurmurModel().to(DEVICE)
model.load_state_dict(torch.load(BEST_MODEL_PATH))

results = evaluate_model(model, test_dl, DEVICE)
```

### 10.4 Rebuilding Dataset
```python
from data.dataset_creation import build_dataset
build_dataset()
```

### 10.5 Creating New Checkpoint from Training
The training automatically:
1. Creates Top-3 checkpoints by balanced accuracy
2. Saves best model to `murmur_server_best_model_final.pt`
3. Saves final epoch model to `murmur_server_final_model.pt`
4. Exports ONNX to `murmur_model_final.onnx`

### 10.6 Modifying Model Architecture
To modify the model, edit `models/murmur_model_small.py`:

- Change Whisper size: Use `murmur_model_base.py` (whisper-base) instead
- Modify attention: Change `attn_V`, `attn_U`, `attn_w` layers
- Add more transformer layers: Increase `num_layers` in temporal
- Change classifier: Modify the `self.classifier` Sequential

### 10.7 Changing Training Parameters
Edit `hs_train.py`:

- Learning rate: Change `lr=1e-4` in AdamW
- Batch size: Modify `BATCH_SIZE` in config.py
- Epochs: Change `epochs=50` in train_murmur_model call
- Early stopping: Modify `patience`, `min_epochs`, `min_delta`

---

## Important Notes

1. **Whisper is Frozen:** The Whisper encoder parameters are not trained. Only the LSTM, Transformer, Attention, and Classifier layers learn during training.

2. **Window-Based Training:** Each audio file is split into multiple 4-second windows during training. The model processes windows independently and loss is computed across all windows.

3. **Frame Length Limit:** Input is truncated/padded to 3000 frames maximum to prevent memory issues with very long recordings.

4. **Class Imbalance:** The model uses Focal Loss and weighted sampling to handle potential class imbalance in the dataset.

5. **Multi-Source Dataset:** The training data comes from 5 different sources, stratified during split to ensure balanced representation.

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| v1.0 | 2024 | Initial model with whisper-small encoder |
| v1.1 | 2025 | Added ONNX export, improved evaluation |

---

*This document is for knowledge transfer and future reference. Last updated: March 2025.*
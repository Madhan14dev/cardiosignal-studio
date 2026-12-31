# Phase 1 ECG Model: Architecture & Training Workflow

## Table of Contents
1. [Overview](#overview)
2. [Training Paradigm](#training-paradigm)
3. [Architecture Components](#architecture-components)
4. [Loss Function](#loss-function)
5. [Data Pipeline](#data-pipeline)
6. [Training Workflow](#training-workflow)
7. [Checkpoint & Resumption](#checkpoint--resumption)
8. [Data Flow](#data-flow)
9. [Key Insights](#key-insights)

---

## Overview

Phase 1 uses **SimCLR (Simple Framework for Contrastive Learning of Visual Representations)** adapted for ECG signals. This is a self-supervised learning approach that learns meaningful embeddings without labeled data by maximizing agreement between augmented views of the same sample.

**Output**: A pretrained encoder producing 128-dimensional embeddings that capture ECG structure, ready for Phase 2 downstream tasks (AFIB classification, etc.)

---

## Training Paradigm

### Self-Supervised SimCLR Framework

- **No labels required**: Learning from ECG signal structure alone
- **Contrastive objective**: Pulls augmented pairs of the same ECG closer while pushing apart different samples
- **Batch-wise negatives**: Uses all samples in batch (N=512) as negatives for contrastive learning
- **Transferable embeddings**: The learned encoder can be fine-tuned for various downstream ECG classification tasks

---

## Architecture Components

### 2.1 QuartzNetEncoder (Feature Extraction Backbone)

Micro-QuartzNet architecture optimized for 1D ECG signals (2500 samples):

```
Input (B, 1, 2500)
    ↓
Stem (C1): Conv1d downsampling
    ↓
Block 1: QuartzBlock (64→64 channels)
    ↓
Block 2: QuartzBlock (64→128 channels)
    ↓
Block 3: QuartzBlock (128→256 channels)
    ↓
Final Conv (C2): 256 channels refinement
    ↓
Global AdaptiveAvgPool1d
    ↓
Dense Layer: 256→128 dims
    ↓
Output: (B, 128) embedding
```

#### Stem Layer (C1)

| Component | Details |
|-----------|---------|
| **Type** | Conv1d → BatchNorm → ReLU |
| **Channels** | 1 → 64 |
| **Kernel Size** | 33 |
| **Stride** | 2 (downsamples temporal dimension by 2x) |
| **Padding** | 16 |

#### Residual Blocks (Block 1, 2, 3)

| Block | In Channels | Out Channels | Kernel Size | Description |
|-------|-------------|--------------|-------------|-------------|
| Block 1 | 64 | 64 | 33 | Maintains spatial resolution within same channel space |
| Block 2 | 64 | 128 | 39 | Doubles feature dimensionality |
| Block 3 | 128 | 256 | 51 | Final expansion to 256 channels |

#### Final Layer (C2)

| Component | Details |
|-----------|---------|
| **Type** | Conv1d → BatchNorm → ReLU |
| **Channels** | 256 → 256 |
| **Kernel Size** | 51 |
| **Padding** | 25 |

#### Pooling & Projection

| Component | Details |
|-----------|---------|
| **Global Average Pool** | AdaptiveAvgPool1d(1) - Compresses temporal dimension to 1 |
| **Dense Layer** | 256 → 128 dims (SimCLR embedding dimension) |
| **Output Shape** | (B, 128) - Fixed 128-dimensional embeddings |

---

### 2.2 QuartzBlock Architecture

Each QuartzBlock uses **depthwise-separable convolutions** with R=3 repetitions for efficiency.

#### Architecture Diagram

```
Input (B, in_ch, L)
    ↓
┌─ Repetition 1 ─┐
│  Depthwise Conv (groups=in_ch)
│  Pointwise Conv (1×1)
│  BatchNorm
│  ReLU
└──────────────→ (B, out_ch, L)
    ↓
┌─ Repetition 2 ─┐
│  Depthwise Conv
│  Pointwise Conv
│  BatchNorm
│  ReLU
└──────────────→ (B, out_ch, L)
    ↓
┌─ Repetition 3 ─┐
│  Depthwise Conv
│  Pointwise Conv
│  BatchNorm
│  (NO ReLU - last layer)
└──────────────→ (B, out_ch, L)
    ↓
Residual Path: 1×1 Conv (projects in_ch → out_ch)
    ↓
[Element-wise Addition]
    ↓
ReLU (applied AFTER addition for gradient flow)
    ↓
Output (B, out_ch, L)
```

#### Key Design Decisions

1. **Depthwise-Separable Convolutions**: Significantly reduces parameters compared to standard convolutions
   - Depthwise: Per-channel spatial filtering (groups=in_channels)
   - Pointwise: Cross-channel feature mixing (1×1 convolution)
   
2. **Post-Activation Residuals**: ReLU applied AFTER residual addition
   - Improves gradient flow through identity path
   - Prevents premature activation squashing
   - Follows modern ResNet pre-activation style

3. **R=3 Repetitions**: Balances representational capacity with computational efficiency
   - Higher R would over-smooth ECG signals
   - R=3 proved optimal for 2500-sample ECG sequences

---

### 2.3 SimCLRModel (Encoder + Projection Head)

#### Forward Pass

```python
Input: x with shape (B, 1, 2500)
    ↓
h = QuartzNetEncoder(x)           # (B, 128) - Main embedding
    ↓
z = ProjectionHead(h)             # (B, 64) - Projection space
    ↓
z_normalized = L2Normalize(z)     # (B, 64) - Unit norm vectors
    ↓
Output: z (used for contrastive loss)
```

#### Projection Head Architecture

```
Input (B, 128)
    ↓
Dense: 128 → 128 channels
    ↓
ReLU
    ↓
Dense: 128 → 64 channels
    ↓
Output (B, 64)
```

**Purpose**: Non-linear transformation that creates a dedicated space for contrastive learning (typically lower-dim than encoder output).

---

## Loss Function

### NT-Xent: Normalized Temperature-scaled Cross-Entropy

The NT-Xent loss is the core learning signal for SimCLR:

$$\mathcal{L}_{NT\text{-}Xent} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

#### Components

| Symbol | Meaning | Value |
|--------|---------|-------|
| $z_i, z_j$ | Two projections from augmented views of same ECG | Learned vectors |
| $\text{sim}(·,·)$ | Cosine similarity | $\in [-1, 1]$ |
| $\tau$ | Temperature parameter | 0.1 |
| $N$ | Batch size | 512 |
| $2N$ | Total projections in batch | 1024 |

#### Mechanism

1. **Positive pair**: $z_i$ and $z_j$ from the same original ECG (with different augmentations)
2. **Numerator**: Similarity between positive pair, scaled by temperature
3. **Denominator**: Sum of exponentials over all projections (positives + all negatives)
4. **Loss**: Negative log of the ratio → pushes positive similarity high, others low

#### Temperature Effect

- **$\tau = 0.1$** (used here): Sharp distribution, strong separation between positives and negatives
- **Higher $\tau$**: Softer distribution, more gradual learning
- **Lower $\tau$**: Sharper distribution, but risk of training instability

#### Training Effect

- For each anchor sample, the model learns to:
  - ✅ Maximize similarity with its augmented positive pair
  - ❌ Minimize similarity with all other 2N-1 samples in the batch
  - Creates discriminative embeddings that are robust to augmentations

---

## Data Pipeline

### 4.1 Data Source

| Component | Details |
|-----------|---------|
| **Format** | WebDataset (.tar archives with pre-packed ECG data) |
| **Datasets** | ptbxl, mitbih_arrhythmia, longterm_af |
| **Signal Length** | 2500 samples per ECG |
| **Samples per Shard** | ~4096 |
| **Total Samples** | total_shards × 4096 |
| **Split** | Separate .tar shard collections for train/val |

### 4.2 GPU Augmentation Strategy

Augmentations are applied **independently** to create two different views (x₁, x₂) of the same ECG:

#### Augmentation Types

| Augmentation | Probability | Effect | Range/Magnitude |
|--------------|------------|--------|-----------------|
| **Additive Gaussian Noise** | 50% | Adds random noise to the signal | ±0.05 × σ(x) |
| **Time-Series Scaling** | 50% | Uniformly scales amplitude | 0.8x to 1.2x |
| **Circular Shift** | 50% | Shifts samples with wraparound | ±50 samples |

#### Why GPU Augmentation?

- **Speed**: Augmentations computed on GPU throughout training (not on CPU)
- **Memory efficiency**: No need to store augmented copies; generated on-the-fly
- **Flexibility**: Easy to modify augmentation strategy without reprocessing data
- **Independence**: Each batch pass creates new random augmentations

#### Implementation (GPUAugmenter)

```python
def forward(self, x):
    # x: (B, 1, 2500)
    
    # Noise
    if torch.rand(1).item() < prob:
        x = x + torch.randn_like(x) * 0.05
    
    # Scaling
    if torch.rand(1).item() < prob:
        scale = torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.2)
        x = x * scale
    
    # Shift
    if torch.rand(1).item() < prob:
        shift = torch.randint(-50, 50, (1,)).item()
        x = torch.roll(x, shifts=shift, dims=-1)
    
    return x
```

### 4.3 DataLoader Configuration

```python
batch_size = 512                    # Contrastive batch size
num_workers = 12                    # Parallel data loading workers
pin_memory = True                   # Pin memory for faster GPU transfer
prefetch_factor = 4                 # Prefetch 4 batches per worker
persistent_workers = True           # Keep workers alive between epochs
shuffling = 5000 (train)            # Shuffle buffer size
resampled = True (train)            # WebDataset resampling mode
```

#### Data Loading Flow

```
Raw .tar shards (ptbxl, mitbih_arrhythmia, longterm_af)
    ↓
WebDataset with resampling (infinite epoch-like behavior)
    ↓
Shuffle buffer (5000 samples)
    ↓
Batch (512 samples)
    ↓
DataLoader with 12 workers
    ↓
GPU via pinned memory
```

---

## Training Workflow

### 5.1 Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| **Epochs** | 80 | Total training iterations |
| **Batch Size** | 512 | Contrastive learning batch |
| **Base Learning Rate** | 3e-4 | Target LR after warmup |
| **Initial Learning Rate** | 1e-6 | Starting LR for safe warmup |
| **Temperature** | 0.1 | NT-Xent sharpness parameter |
| **Warmup Epochs** | 3 | Duration of warmup phase |
| **Warmup Steps** | 10% of total | Computed from total training steps |
| **Gradient Accumulation** | 1 | Steps to accumulate before optimizer step |
| **Early Stopping Patience** | 10 | Epochs without improvement before stopping |

### 5.2 Learning Rate Schedule

#### Warmup + Cosine Annealing

```
LR
│     ╱╲
│    ╱  ╲___
│   ╱      ╲___
│  ╱           ╲___
│ ╱                ╲___
└─────────────────────────────── Steps
  Warmup (10%)    Cosine Annealing (90%)
  1e-6 → 3e-4     3e-4 → 0
```

#### Schedule Details

1. **Warmup Phase** (10% of total steps):
   - Linear ramp: 1e-6 → 3e-4
   - Allows model to stabilize before aggressive training
   
2. **Main Phase** (90% of total steps):
   - Cosine annealing decay: 3e-4 → 0
   - Smooth convergence with implicit regularization

#### Scheduler Stepping

- **Per batch** (not per epoch)
- Updates immediately after optimizer step
- Finer control than epoch-based scheduling

### 5.3 Training Loop (Per Epoch)

#### Step 1: Load Batch

```python
batch = next(train_loader)
ecg = batch[0]              # Shape: (512, 1, 2500)
ecg = ecg.to(device, non_blocking=True)
```

#### Step 2: Create Augmented Views

```python
# Independent augmentations for contrastive learning
x1 = augmenter(ecg)  # Different random transformations
x2 = augmenter(ecg)  # Different random transformations
```

#### Step 3: Forward Pass (Mixed Precision)

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    # Forward through model
    z1 = model(x1)      # (512, 64)
    z2 = model(x2)      # (512, 64)
    
    # L2 normalization for cosine similarity
    z1 = torch.nn.functional.normalize(z1, dim=1)
    z2 = torch.nn.functional.normalize(z2, dim=1)
    
    # Compute NT-Xent loss
    loss = criterion(z1, z2)        # Scalar
    loss = loss / ACCUMULATION_STEPS
```

#### Step 4: Backward Pass

```python
# Scale loss for mixed precision
scaler.scale(loss).backward()

# Unscale gradients for checking
if (train_batches + 1) % ACCUMULATION_STEPS == 0:
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    
    # Step scheduler AFTER optimizer step
    scheduler.step()
    global_step += 1
```

#### Step 5: Update Model

```python
# AdamW optimizer (with weight decay regularization)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-6,              # Initial LR (will be warmup'd)
    weight_decay=1e-4,    # L2 regularization
    fused=True            # If CUDA 11.8+ supported
)
```

#### Step 6: Training Monitoring

```python
current_lr = optimizer.param_groups[0]['lr']
loop.set_postfix(loss=loss.item(), lr=f"{current_lr:.2e}")

# Log results
logger.info(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, LR = {current_lr:.2e}")
```

### 5.4 Validation Loop (Per Epoch)

```python
model.eval()
total_val_loss = 0
val_batches = 0

with torch.no_grad():  # No gradients needed
    for batch in val_loader:
        ecg = batch[0].to(device, non_blocking=True)
        
        # Create augmented views (same as training)
        v1 = augmenter(ecg)
        v2 = augmenter(ecg)
        
        # Forward pass (same mixed precision)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z1 = model(v1)
            z2 = model(v2)
            z1 = torch.nn.functional.normalize(z1, dim=1)
            z2 = torch.nn.functional.normalize(z2, dim=1)
            
            loss = criterion(z1, z2)
        
        total_val_loss += loss.item()
        val_batches += 1

avg_val_loss = total_val_loss / val_batches
logger.info(f"Epoch {epoch+1}: Val Loss = {avg_val_loss:.4f}")
```

### 5.5 Model Saving Strategy

#### Best Model Checkpoint

Triggered when validation loss improves:

```python
if avg_val_loss < best_val_loss:
    best_val_loss = avg_val_loss
    patience_counter = 0
    
    # Save full model (for resuming training)
    torch.save(model.state_dict(),
               os.path.join(CHECKPOINT_DIR, "simclr_best.pt"))
    
    # Save encoder only (for downstream tasks)
    torch.save(model.encoder.state_dict(), ENCODER_SAVE_PATH)
    
    logger.info("✓ Best model saved")
```

#### Early Stopping

```python
else:
    patience_counter += 1
    logger.info(f"No improvement ({patience_counter}/{PATIENCE})")
    
    if patience_counter >= PATIENCE:
        logger.info("Early stopping triggered")
        break
```

---

### 5.6 Mixed Precision & Performance Optimizations

#### CUDA Optimizations

```python
torch.backends.cudnn.benchmark = True       # Optimizes conv algorithms
torch.backends.cudnn.allow_tf32 = True      # Allows tensor float 32
torch.cuda.matmul.allow_tf32 = True         # Matrix multiply precision
```

#### Automatic Mixed Precision (AMP)

```python
scaler = torch.amp.GradScaler('cuda')       # Gradient scaling

with torch.autocast(device_type="cuda", 
                    dtype=torch.bfloat16):   # Forward in bfloat16
    z1 = model(x1)
    z2 = model(x2)
    loss = criterion(z1, z2)

# Backward in fp32 (scaled loss)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

#### Benefits

- **Speed**: bfloat16 computations are faster than fp32
- **Memory**: Reduced memory footprint
- **Stability**: Gradients kept in fp32 for numerical stability
- **Accuracy**: Minimal precision loss (bfloat16 maintains good range)

#### Fused AdamW

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    fused=True  # Kernel-fused operator (CUDA 11.8+)
)
```

- Single CUDA kernel for entire optimizer step
- ~10-15% speedup over standard AdamW

---

## Checkpoint & Resumption

### Checkpoint Contents

Saved to `simclr_last.pt` after each epoch:

```python
checkpoint = {
    "epoch": current_epoch,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "scaler": scaler.state_dict(),
    "best_val_loss": best_val_loss,
    "patience_counter": patience_counter
}
torch.save(checkpoint, RESUME_PATH)
```

### Resumption Logic

```python
start_epoch = 0
best_val_loss = float("inf")
patience_counter = 0

if os.path.exists(RESUME_PATH):
    logger.info("Resuming from checkpoint...")
    
    checkpoint = torch.load(RESUME_PATH, map_location=device)
    
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    
    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint["best_val_loss"]
    patience_counter = checkpoint.get("patience_counter", 0)
    
    logger.info(f"Resumed from epoch {start_epoch}")
```

### Why Complete State Restoration?

- **Optimizer state**: AdamW momentum/velocity buffers
- **Scheduler state**: Current learning rate scheduling state
- **Scaler state**: Gradient scaling factors for AMP
- **Ensures**: Training continues exactly as if uninterrupted

---

## Data Flow

### Complete Forward & Loss Flow

```
┌─────────────────────────────────────────────────────────────┐
│                      Raw ECG Batch                           │
│                    (B, 1, 2500)                              │
└────────────────────────────┬────────────────────────────────┘
                             │
                ┌────────────┴────────────┐
                │                         │
        ┌───────▼────────┐       ┌───────▼────────┐
        │ GPUAugmenter   │       │ GPUAugmenter   │
        │ (Independent)  │       │ (Independent)  │
        └───────┬────────┘       └───────┬────────┘
                │                        │
                │ x₁ (B, 1, 2500)       │ x₂ (B, 1, 2500)
                │                        │
        ┌───────▼────────────────────────▼────────┐
        │   QuartzNetEncoder                       │
        │   Stem + 3 Blocks + Final Conv + Pool   │
        └───────┬────────────────────────┬────────┘
                │                        │
                │ h₁ (B, 128)           │ h₂ (B, 128)
                │                        │
        ┌───────▼────────┐      ┌───────▼────────┐
        │ ProjectionHead │      │ ProjectionHead │
        │ 128 → 64 dims  │      │ 128 → 64 dims  │
        └───────┬────────┘      └───────┬────────┘
                │                       │
                │ (B, 64)              │ (B, 64)
                │                       │
        ┌───────▼────────┐      ┌───────▼────────┐
        │  L2 Normalize  │      │  L2 Normalize  │
        │  Unit vectors  │      │  Unit vectors  │
        └───────┬────────┘      └───────┬────────┘
                │                       │
                │ z₁ (B, 64)           │ z₂ (B, 64)
                │                       │
                └───────┬───────────────┘
                        │
                ┌───────▼──────────────┐
                │   NTXentLoss         │
                │ Cosine Similarity    │
                │ Temperature Scaling  │
                │ Cross-Entropy Loss   │
                └───────┬──────────────┘
                        │
                        │ Loss (scalar)
                        │
                ┌───────▼──────────────┐
                │  Backward Pass       │
                │  GradScaler & AMP    │
                │  Optimizer Step      │
                │ Scheduler Step       │
                └───────┬──────────────┘
                        │
                        ▼
                  Model Updated
```

---

## Key Insights

### 1. Self-Supervised Advantage

- **No labels required**: Learns from ECG signal structure inherently
- **Large-scale training**: Can utilize massive unlabeled ECG datasets
- **Transfer learning**: Pretrained encoder transfers well to downstream tasks

### 2. Contrastive Learning Principle

- **Positive pair**: Same ECG with different augmentations → attract
- **Negative samples**: Different ECGs in batch → repel
- **Batch size matters**: Larger batch = more negatives = stronger learning signal
  - Batch size 512 is deliberate (large enough for stable contrastive learning)

### 3. Architecture Efficiency

- **Depthwise-separable convolutions**: Reduce parameters by ~8-9× vs standard convolutions
- **QuartzNet design**: Optimized for 1D sequential data (ECG)
- **Global average pooling**: Aggregates temporal dimension without learnable parameters
- **Low computational cost**: Can train with modest GPU resources

### 4. Augmentation Strategy

- **ECG-specific augmentations**: Noise, scaling, circular shift (preserve temporal structure)
- **GPU computation**: On-device augmentation prevents data loading bottleneck
- **Probability-based**: Each augmentation applied with 50% chance for variability
- **Independent views**: x₁ and x₂ get different random transformations (critical for contrastive learning)

### 5. Training Stability

- **Mixed precision (bfloat16)**: Speeds up training while maintaining stability
- **Warmup phase**: Prevents optimizer instability at the start
- **Cosine annealing**: Smooth LR decay improves convergence
- **Gradient scaling**: AMP scales loss to prevent underflow in bfloat16

### 6. Checkpoint Strategy

- **Full state restoration**: Complete optimizer/scheduler state preserved
- **Best model tracking**: Saves encoder for downstream use
- **Early stopping**: Prevents overfitting with patience counter
- **Resumable training**: Can restart training from exact checkpoint without restarting

### 7. Validation Methodology

- **Same augmentation strategy**: Validation uses same GPUAugmenter for consistent evaluation
- **No gradients**: Validation loop uses torch.no_grad() to save memory
- **Consistent loss computation**: Uses same NT-Xent loss as training

### 8. Output Artifacts

After training:

| File | Contents | Use Case |
|------|----------|----------|
| `simclr_best.pt` | Full model (encoder + projector) | Resume training / analysis |
| `ecg_encoder.pt` | Encoder only (no projector) | Phase 2 fine-tuning / inference |
| `phase1_training.log` | Training logs (loss, LR, epochs) | Debugging / analysis |
| `simclr_last.pt` | Latest checkpoint | Resume interrupted training |

---

## Summary

**Phase 1 Training** is a self-supervised pretraining stage using SimCLR that:

1. ✅ Learns 128-dimensional ECG embeddings without labeled data
2. ✅ Uses contrastive learning with NT-Xent loss on augmented ECG pairs
3. ✅ Employs efficient depthwise-separable QuartzNet encoder
4. ✅ Applies GPU-accelerated augmentations (noise, scaling, shift)
5. ✅ Uses mixed precision (bfloat16) for speed and stability
6. ✅ Implements warmup + cosine annealing learning rate schedule
7. ✅ Performs batch-size aware contrastive learning (N=512)
8. ✅ Saves encoder embeddings for Phase 2 downstream tasks

The resulting pretrained encoder (`ecg_encoder.pt`) captures domain-specific ECG knowledge and serves as a powerful feature extractor for Phase 2 classification tasks (AFIB detection, arrhythmia classification, etc.).

---

## References & Related Files

- **Training Script**: `training/phase1_train.py`
- **Encoder Architecture**: `models/quartznet_encoder.py`
- **QuartzNet Blocks**: `models/quartznet_blocks.py`
- **Barlow Twins Model**: `models/barlowtwins_model.py`
- **Loss Function**: `losses/barlowtwins_loss.py`
- **Data Loading**: `data/phase1_dataloader.py`
- **GPU Augmentation**: `utils/gpu_augmenter.py`
- **Learning Rate Scheduler**: `utils/lr_scheduler.py`


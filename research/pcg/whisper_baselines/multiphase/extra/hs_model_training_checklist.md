# HS Model Training Checklist

A comprehensive checklist to ensure proper setup and execution of hs_model training.

---

## 1. Dataset Validation

### Split Correctness
- [x] Train / val / test loaded from split JSON
- [x] No overlap between splits
- [x] Stratification by label + source

### Metadata Correctness
- [x] Each sample has: label, source, duration
- [x] Labels are only 0 / 1

### Duration Sanity
- [x] No corrupted files
- [x] No zero-length audio
- [x] < 2 sec samples down-weighted (duration factor < 1)

---

## 2. Audio Processing

### Sample Rate Consistency
- [x] All audio already at same sample rate (e.g., 16k)
- [x] No resampling inside Dataset

### Normalization
- [x] Applied once per file (not repeatedly expensive)
  - **Implementation**: RMS normalization in `MurmurDataset.__getitem__`

---

## 3. Dataset Loader

### Dynamic Segmentation
- [x] Random window sampling enabled

### Multi-Window (IMPORTANT)
- [x] `num_windows = 2` (or 3 if GPU allows)

---

## 4. DataLoader Settings

### Performance Tuning
- [x] `num_workers=6–8`
- [x] `pin_memory=True`
- [x] `persistent_workers=True`
- [x] `prefetch_factor=4`

### Batch Size
- [x] Fits GPU memory
- [x] Adjusted for multi-window: `effective batch = batch_size × num_windows`

---

## 5. Sampling Strategy

### Class Balancing
- [x] Weighted sampler based on label

### Duration Weighting
- [x] Short samples (<3s) have lower weight

---

## 6. Model Setup

### Device
- [x] Using GPU (cuda)

### Model Initialization
- [x] Loaded correctly
- [x] No missing keys in state_dict

---

## 7. Training Loop

### Loss
- [x] Focal Loss or weighted CE

### Optimizer
- [x] AdamW (lr = 1e-4)

### Scheduler
- [x] ReduceLROnPlateau

---

## 8. Early Stopping (CRITICAL)

### Stable Setup
- [x] patience = 8
- [x] min_epochs = 15
- [x] min_delta = 0.002

### Validation Smoothing
- [x] Moving average over last 3 epochs

---

## 9. Multi-Window Handling

### Flatten Correctly
- [x] `(B, W, T) → (B*W, T)`

### Labels Expanded
- [x] `y → y` repeated W times

---

## 10. Logging

### Print Per Epoch
- [x] Train loss
- [x] Val loss
- [x] Balanced accuracy (raw + smoothed)

### Save
- [x] Best model
- [x] Checkpoint
- [x] Keep top-K checkpoints (e.g., best 3)
- [x] Save final model separately

---

## 11. Additional Best Practices

### Reproducibility
- [x] Set random seeds for PyTorch, NumPy, Python random
- [x] Document CUDA/cuDNN version (printed at startup)
- [ ] Record dataset version and split JSON hash (optional)

### Mixed Precision (if GPU supports)
- [x] Use `torch.cuda.amp` for faster training
- [x] Gradient scaling to avoid underflow

### Gradient Management
- [x] Gradient clipping (norm or value)
- [ ] Check for gradient explosion/vanishing (monitor loss spikes)

### Model Inspection
- [x] Print model summary (parameters)
- [ ] Verify model output shape matches expectations

### Evaluation Metrics
- [x] Confusion matrix on test set
- [x] ROC curve and AUC
- [x] Calibration curve (Brier score)
- [x] Threshold optimization (F1-optimal)
- [x] Sensitivity at target specificity (e.g., 85% and 90%)
- [x] Precision-Recall curve

### Logging & Monitoring
- [x] Log metrics to file (CSV/JSON)
- [ ] Optional: TensorBoard or WandB integration
- [x] Save learning rate schedule (in CSV)
- [ ] Track GPU memory usage

### Checkpoint Management
- [ ] Keep top-K checkpoints (e.g., best 3)
- [ ] Save final model separately
- [ ] Save optimizer and scheduler states
- [ ] Include epoch number in saved filenames

### Post-Training
- [x] Export model (ONNX/TorchScript) for deployment
- [x] Create inference script with example
- [x] Document expected input format and preprocessing
- [ ] Benchmark inference speed

---

*Last updated: 2026-03-26*
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.transformer")

import torch
import numpy as np
import random
from tqdm import tqdm
from torch.utils.data import DataLoader
import os
from datetime import datetime
from sklearn.metrics import (
    classification_report,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    brier_score_loss
)

def sensitivity_at_specificity(y_true, y_prob, target_spec=0.85):
    """Compute sensitivity at a given specificity threshold."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1 - fpr

    idx = np.where(specificity >= target_spec)[0]

    if len(idx) == 0:
        return None, None, None

    best_idx = idx[-1]
    return tpr[best_idx], thresholds[best_idx], specificity[best_idx]
from config import *
from data.dataset_builder import MurmurDataset
from data.dataset_loader import get_dataset_by_split
from models.murmur_model_small import MurmurModel
from losses.focal_loss import FocalLoss
from metrics import validate_murmur_model, evaluate_model

# ---------------------------------------------------
# PATHS
# ---------------------------------------------------
BASE_DIR = "/home/hariramanan/Project/madhan/hs_model_dir_v2/hs_model_dir"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoint", "murmur_server_checkpoint_final_2.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "murmur_server_best_model_final_2.pt")
FINAL_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "murmur_server_final_model_final_2.pt")
LOG_CSV_PATH = os.path.join(BASE_DIR, "logs", "training_log_final_2.csv")
TOP_K_CHECKPOINTS = 3  # Keep top-K best models

# ---------------------------------------------------
# CSV LOGGING SETUP
# ---------------------------------------------------
import csv

def init_csv_logger(log_path):
    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'epoch', 'train_loss', 'val_loss', 'bal_acc', 'smoothed_bal_acc',
            'best_bal_acc', 'learning_rate', 'wait'
        ])

def log_epoch_csv(log_path, epoch, train_loss, val_loss, bal_acc,
                  smoothed_bal_acc, best_bal_acc, lr, wait):
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
            f"{bal_acc:.6f}", f"{smoothed_bal_acc:.6f}",
            f"{best_bal_acc:.6f}", f"{lr:.2e}", wait
        ])

init_csv_logger(LOG_CSV_PATH)

# ---------------------------------------------------
# CHECKPOINT MANAGEMENT (Top-K)
# ---------------------------------------------------
import heapq

class TopKCheckpointManager:
    def __init__(self, k, base_path):
        self.k = k
        self.base_path = base_path
        self.checkpoints = []  # heap of (bal_acc, epoch, path)

    def maybe_save(self, model, optimizer, scheduler, epoch, bal_acc):
        # Save checkpoint with epoch in filename
        ckpt_path = f"{self.base_path}_epoch{epoch:03d}_bal{bal_acc:.4f}.pt"

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_bal_acc": bal_acc
        }, ckpt_path)

        heapq.heappush(self.checkpoints, (bal_acc, epoch, ckpt_path))

        # Remove worst if exceeding top-K
        if len(self.checkpoints) > self.k:
            worst_bal, worst_ep, worst_path = heapq.heappop(self.checkpoints)
            if os.path.exists(worst_path):
                os.remove(worst_path)
                print(f"Removed old checkpoint: {os.path.basename(worst_path)}")

topk_manager = TopKCheckpointManager(TOP_K_CHECKPOINTS, os.path.join(BASE_DIR, "hs_model", "checkpoint"))

# ---------------------------------------------------
# LOAD DATA SPLIT
# ---------------------------------------------------

train_meta = get_dataset_by_split("train", SPLIT_JSON)
val_meta   = get_dataset_by_split("val", SPLIT_JSON)
test_meta  = get_dataset_by_split("test", SPLIT_JSON)

print(f"Train files: {len(train_meta)}")
print(f"Val files:   {len(val_meta)}")
print(f"Test files:  {len(test_meta)}")

# ---------------------------------------------------
# DATASET
# ---------------------------------------------------

train_ds = MurmurDataset(AUDIO_DIR, train_meta)
val_ds   = MurmurDataset(AUDIO_DIR, val_meta)
test_ds  = MurmurDataset(AUDIO_DIR, test_meta)

# ---------------------------------------------------
# CLASS BALANCING
# ---------------------------------------------------

train_labels = [v["label"] for v in train_meta.values()]

class_counts = np.bincount(train_labels)
class_weights = 1.0 / class_counts

# Duration weighting
duration_factors = []
for meta in train_meta.values():
    dur = meta["duration"]
    if dur < 3:
        dur_factor = 0.3
    elif dur < 6:
        dur_factor = 0.7
    else:
        dur_factor = 1.0
    duration_factors.append(dur_factor)

# Combine class weight and duration factor
sample_weights = [
    class_weights[meta["label"]] * factor
    for meta, factor in zip(train_meta.values(), duration_factors)
]

sampler = torch.utils.data.WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# ---------------------------------------------------
# DATALOADER
# ---------------------------------------------------

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=4,             
    pin_memory=True,
    persistent_workers=True,   
    prefetch_factor=2         
)

val_dl = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_dl = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# ---------------------------------------------------
# CHECKPOINT FUNCTIONS
# ---------------------------------------------------

def save_checkpoint(epoch, model, optimizer, scheduler, best_bal_acc):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_bal_acc": best_bal_acc
    }, CHECKPOINT_PATH)


def load_checkpoint(model, optimizer, scheduler):
    if os.path.exists(CHECKPOINT_PATH):
        print("Loading checkpoint...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])

        return checkpoint["epoch"] + 1, checkpoint["best_bal_acc"]

    return 0, 0.0

# ---------------------------------------------------
# TRAINING FUNCTION
# ---------------------------------------------------

def train_murmur_model(model, train_loader, val_loader, epochs):

    # Model inspection: print parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Summary")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    labels = [v["label"] for v in train_meta.values()]
    pos = sum(labels)
    neg = len(labels) - pos

    weights = torch.tensor([1.0, neg / (pos + 1e-6)], device=DEVICE)
    alpha = weights / weights.sum()

    loss_fn = FocalLoss(alpha=alpha)

    whisper_params = []
    head_params = []

    for name, param in model.named_parameters():
        if "encoder" in name:
            if param.requires_grad:
                whisper_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": whisper_params, "lr": 1e-5},   # small LR
        {"params": head_params, "lr": 1e-4}       # larger LR
    ])

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[1e-5, 1e-4],  # whisper, head
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        pct_start=0.1,        # warmup
        anneal_strategy='cos',
        div_factor=10,
        final_div_factor=100
    )

    # Mixed precision training - REMOVED for stability

    patience = 8
    min_epochs = 15
    min_delta = 0.002
    grad_clip_norm = 1.0  # Gradient clipping

    wait = 0
    best_bal_acc = 0.0

    val_history = []
    smooth_k = 3 

    start_epoch, best_bal_acc = load_checkpoint(model, optimizer, scheduler)

    for ep in range(start_epoch, epochs):

        model.train()
        
        total_loss = 0.0
        # Create tqdm progress bar for training
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}", leave=True)
        for step, (wav, y) in enumerate(pbar):
            # if ep == 0 and step < 2:
            #     print("Original wav shape:", wav.shape)
            optimizer.zero_grad()
            B, W, T = wav.shape
            wav = wav.view(B * W, T)
            # if ep == 0 and step < 2:
            #     print("Flattened wav shape:", wav.shape)
            y = y.unsqueeze(1).repeat(1, W).view(-1)
            # if ep == 0 and step < 2:
            #     print("Labels shape:", y.shape)
            mask = (wav.abs().sum(dim=1) > 0)
            wav = wav[mask]
            y = y[mask]
            wav, y = wav.to(DEVICE), y.to(DEVICE)

            logits = model(wav)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = total_loss / len(train_loader)

        # ---------------- VALIDATION ----------------
        val_loss, bal_acc = validate_murmur_model(
            model, val_loader, loss_fn, DEVICE
        )

        val_history.append(bal_acc)

        if len(val_history) >= smooth_k:
            smooth_bal_acc = np.mean(val_history[-smooth_k:])
        else:
            smooth_bal_acc = bal_acc

        print(f"\nEpoch {ep+1}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        print(f"Bal Acc:    {bal_acc:.4f} (smoothed: {smooth_bal_acc:.4f})")

        # Log to CSV
        current_lr = optimizer.param_groups[0]['lr']
        log_epoch_csv(LOG_CSV_PATH, ep+1, avg_train_loss, val_loss,
                      bal_acc, smooth_bal_acc, best_bal_acc, current_lr, wait)

        # ---------------- CHECKPOINT (Top-K) ----------------
        topk_manager.maybe_save(model, optimizer, scheduler, ep+1, bal_acc)

        # Also save the standard checkpoint for resuming
        save_checkpoint(ep, model, optimizer, scheduler, best_bal_acc)

        # ---------------- EARLY STOPPING ----------------

        improved = smooth_bal_acc > (best_bal_acc + min_delta)

        if improved:
            best_bal_acc = smooth_bal_acc
            wait = 0

            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("Best model saved")

        else:
            wait += 1
            print(f"No improvement ({wait}/{patience})")

        if ep < min_epochs:
            continue

        if wait >= patience:
            print("Early stopping triggered")
            break

    # After training, save final model
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    print(f"Final model saved to: {FINAL_MODEL_PATH}")

# ---------------------------------------------------
# RUN TRAINING
# ---------------------------------------------------

model = MurmurModel().to(DEVICE)

train_murmur_model(model, train_dl, val_dl, epochs=50)

# ---------------------------------------------------
# TEST EVALUATION
# ---------------------------------------------------

print("\n" + "="*60)
print("FINAL TEST EVALUATION")
print("="*60)

results = evaluate_model(model, test_dl, DEVICE)

report_path = os.path.join(BASE_DIR, "logs", "evaluation_server_report_final_2.txt")

with open(report_path, "w") as f:
    f.write("====================================================\n")
    f.write(" Heart Sound Murmur Classification Report\n")
    f.write("====================================================\n")
    f.write(f"Generated on: {datetime.now()}\n\n")

    f.write(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}\n")
    f.write(f"ROC-AUC: {results['roc_auc']:.4f}\n")
    f.write(f"F1 Score: {results['f1_score']:.4f}\n")
    f.write(f"Brier Score: {results['brier_score']:.4f}\n")
    f.write(f"Optimal Threshold (F1): {results['optimal_threshold']:.4f}\n")
    f.write(f"Optimal F1: {results['optimal_f1']:.4f}\n\n")

    if results['sensitivity_85'] is not None:
        f.write(f"Sensitivity @ 85% Specificity: {results['sensitivity_85']:.4f} (threshold={results['threshold_85']:.4f})\n")
    if results['sensitivity_90'] is not None:
        f.write(f"Sensitivity @ 90% Specificity: {results['sensitivity_90']:.4f} (threshold={results['threshold_90']:.4f})\n")
    f.write("\n")

    f.write("Confusion Matrix:\n")
    cm = results["confusion_matrix"]
    f.write(f"      Pred 0  Pred 1\n")
    f.write(f"True 0  {cm[0,0]:<6}  {cm[0,1]:<6}\n")
    f.write(f"True 1  {cm[1,0]:<6}  {cm[1,1]:<6}\n\n")

    f.write("Classification Report:\n")
    f.write(results["classification_report"])

    f.write("\nROC Curve Data (first 10 points):\n")
    roc = results["roc_curve"]
    for i in range(min(10, len(roc["fpr"]))):
        f.write(f"FPR: {roc['fpr'][i]:.4f}, TPR: {roc['tpr'][i]:.4f}, T: {roc['thresholds'][i]:.4f}\n")

print(f"Evaluation report saved at:\n{report_path}")

# ---------------------------------------------------
# POST-TRAINING: EXPORT TO ONNX
# ---------------------------------------------------
onnx_path = os.path.join(BASE_DIR, "hs_model", "murmur_model_final_2.onnx")
dummy_input = torch.randn(1, 2000).to(DEVICE)  # 1 second at 2000 Hz

model.eval()
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['logits'],
    dynamic_axes={
        'input': {0: 'batch_size', 1: 'sequence_length'},
        'logits': {0: 'batch_size'}
    }
)
print(f"Model exported to ONNX: {onnx_path}")
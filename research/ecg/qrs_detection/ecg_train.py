from pathlib import Path
import os
import json
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import logging

from models.ecg_encoder import ECGEncoder
from data.ecg_dataset import build_ecg_dataloader

# =====================================================
# CONFIG
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 256
EPOCHS = 50
LR = 1e-3
BASE_DIR = str(Path(__file__).resolve().parent)
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoint")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(BASE_DIR,"ecg_model", "best_ecg_model.pt")
LAST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pt")
HISTORY_PATH = os.path.join(CHECKPOINT_DIR, "training_history.json")

TRAIN_SHARDS = sorted(glob.glob(os.path.join(BASE_DIR, "dataset/ecg_dataset_res/*/train-*.tar")))
VAL_SHARDS   = sorted(glob.glob(os.path.join(BASE_DIR, "dataset/ecg_dataset_res/*/val-*.tar")))

# Verify shards were found
if not TRAIN_SHARDS:
    raise FileNotFoundError(f"No training shards found at pattern: {os.path.join(BASE_DIR, 'dataset/ecg_dataset_res/*/train-*.tar')}")
if not VAL_SHARDS:
    raise FileNotFoundError(f"No validation shards found at pattern: {os.path.join(BASE_DIR, 'dataset/ecg_dataset_res/*/val-*.tar')}")

CHECKPOINT_INTERVAL = 5  # save checkpoint every N epochs (reduce I/O overhead)
PATIENCE = 7  # early stopping patience

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(f"Found {len(TRAIN_SHARDS)} training shards, {len(VAL_SHARDS)} validation shards")

# =====================================================
# LOSS & AMP CONFIG
# =====================================================

USE_AMP = torch.cuda.is_available()

scaler = GradScaler("cuda", enabled=USE_AMP)

if USE_AMP:
    logger.info("AMP (Mixed Precision) enabled")
else:
    logger.info("AMP disabled (CPU or unsupported)")

def build_loss():
    pos_weight = torch.tensor([5.0]).to(DEVICE)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# =====================================================
# METRICS
# =====================================================

def compute_metrics(logits, targets):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    TP = (preds * targets).sum().item()
    FP = ((preds == 1) & (targets == 0)).sum().item()
    FN = ((preds == 0) & (targets == 1)).sum().item()
    TN = ((preds == 0) & (targets == 0)).sum().item()

    precision = TP / (TP + FP + 1e-6)
    recall = TP / (TP + FN + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-6)

    return precision, recall, f1, accuracy

# =====================================================
# MASK ALIGNMENT
# =====================================================

def downsample_mask(mask, target_len):
    mask = mask.unsqueeze(1)
    mask = torch.nn.functional.interpolate(mask, size=target_len, mode="nearest")
    return mask.squeeze(1)

# =====================================================
# TRAIN / VALIDATE
# =====================================================

def train_one_epoch(model, loader, optimizer, criterion, epoch, total_epochs):
    model.train()
    total_loss = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{total_epochs}")

    for step, (ecg, mask) in enumerate(pbar):

        ecg = ecg.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)

        # GPU normalization (much faster than CPU)
        ecg = (ecg - ecg.mean(dim=-1, keepdim=True)) / (ecg.std(dim=-1, keepdim=True) + 1e-6)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=USE_AMP):
            logits, _ = model(ecg)
            mask_ds = downsample_mask(mask, logits.shape[1])
            loss = criterion(logits, mask_ds)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / (step + 1)


def validate(model, loader, criterion):
    model.eval()
    total_loss = 0

    all_precision = []
    all_recall = []
    all_f1 = []
    all_accuracy = []

    pbar = tqdm(loader, desc="Validating")

    with torch.no_grad():
        for step, (ecg, mask) in enumerate(pbar):

            ecg = ecg.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            # GPU normalization
            ecg = (ecg - ecg.mean(dim=-1, keepdim=True)) / (ecg.std(dim=-1, keepdim=True) + 1e-6)

            with autocast("cuda", enabled=USE_AMP):
                logits, _ = model(ecg)
                mask_ds = downsample_mask(mask, logits.shape[1])
                loss = criterion(logits, mask_ds)

            total_loss += loss.item()

            precision, recall, f1, accuracy = compute_metrics(logits, mask_ds)
            all_precision.append(precision)
            all_recall.append(recall)
            all_f1.append(f1)
            all_accuracy.append(accuracy)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

    return (
        total_loss / (step + 1),
        sum(all_precision) / len(all_precision),
        sum(all_recall) / len(all_recall),
        sum(all_f1) / len(all_f1),
        sum(all_accuracy) / len(all_accuracy),
    )

# =====================================================
# CHECKPOINTING
# =====================================================

def save_checkpoint(epoch, model, optimizer, scheduler, scaler, best_val, history):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val": best_val,
        "history": history
    }, LAST_CHECKPOINT)


def load_checkpoint(model, optimizer, scheduler, scaler):
    if os.path.exists(LAST_CHECKPOINT):
        logger.info("Resuming from checkpoint...")
        ckpt = torch.load(LAST_CHECKPOINT, map_location=DEVICE, weights_only=False)

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])

        return ckpt["epoch"], ckpt["best_val"], ckpt["history"]

    return 0, float("inf"), []

# =====================================================
# MAIN
# =====================================================

def main():
    logger.info("Building dataloaders...")

    train_loader = build_ecg_dataloader(TRAIN_SHARDS, BATCH_SIZE, shuffle=True, num_workers=12)
    val_loader   = build_ecg_dataloader(VAL_SHARDS, BATCH_SIZE, shuffle=False, num_workers=4)

    logger.info("Initializing model...")

    model = ECGEncoder().to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
    )

    criterion = build_loss()

    start_epoch, best_val, history = load_checkpoint(
        model, optimizer, scheduler, scaler
    )

    patience_counter = 0

    for epoch in range(start_epoch, EPOCHS):

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, epoch, EPOCHS)

        val_loss, precision, recall, f1, accuracy = validate(model, val_loader, criterion)

        scheduler.step(val_loss)

        logger.info(
            f"Epoch {epoch+1}: Train={train_loss:.4f} | Val={val_loss:.4f} "
            f"| Precision={precision:.4f} | Recall={recall:.4f} | F1={f1:.4f} | Acc={accuracy:.4f}"
        )

        # Save history
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy
        })

        with open(HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2)

        # Best model
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            logger.info("✓ Best model updated")
            patience_counter = 0
        else:
            patience_counter += 1

        # Save checkpoint (throttled to reduce I/O overhead)
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0 or (epoch + 1) == EPOCHS:
            save_checkpoint(epoch, model, optimizer, scheduler, scaler, best_val, history)

        # Early stopping
        if patience_counter >= PATIENCE:
            logger.info("Early stopping triggered")
            break

    logger.info("Training complete")


if __name__ == "__main__":
    main()

import warnings
from cryptography.utils import CryptographyDeprecationWarning
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=CryptographyDeprecationWarning)
    import paramiko
import os
import json
import logging
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    roc_curve,
    classification_report
)
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from data.dataset import PCGDataset
from models.finetune_model import PCGClassifier
from losses.focal_loss import FocalLoss
from models.cnn_encoder import PCGEncoder
from utils.gpu_augment import GPUSpecAugment
# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("finetune_training_cnn_2.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

BASE_DIR = str(Path(__file__).resolve().parent)
META_PATH = os.path.join(BASE_DIR, "dataset", "meta_map_nn.json")
PRETRAINED_ENCODER = os.path.join(BASE_DIR, "hs_model", "pcg_ssl_encoder_best_cnn_v2.pth")

BATCH_SIZE = 32
EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 50
PATIENCE = 5

LR_STAGE1 = 1e-3
LR_STAGE2 = 1e-4

BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "best_finetuned_model_cnn_2.pt")
CHECKPOINT_STAGE1_PATH = os.path.join(BASE_DIR, "hs_model", "checkpoint_stage_cnn_2.1.pt")
CHECKPOINT_STAGE2_PATH = os.path.join(BASE_DIR, "hs_model", "checkpoint_stage_cnn_2.2.pt")
HISTORY_PATH = os.path.join(BASE_DIR, "hs_model", "finetune_history_cnn_2.json")

# Create output directories
os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)

# ---------------------------------------------------
# VALIDATION: PRETRAINED ENCODER EXISTS
# ---------------------------------------------------

logger.info(f"Checking pretrained encoder: {PRETRAINED_ENCODER}")

if not os.path.exists(PRETRAINED_ENCODER):
    logger.error(f"ERROR: Pretrained encoder not found at {PRETRAINED_ENCODER}")
    logger.error(f"Please run SSL training first: python ssl_train.py")
    raise FileNotFoundError(f"Encoder weights missing: {PRETRAINED_ENCODER}")

logger.info("✓ Pretrained encoder file exists")

# ---------------------------------------------------
# DATA
# ---------------------------------------------------

logger.info("Loading datasets...")

train_ds = PCGDataset(META_PATH, "train")
val_ds = PCGDataset(META_PATH, "val")

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)
val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

logger.info(f"Train samples: {len(train_ds)}")
logger.info(f"Val samples: {len(val_ds)}")

# ---------------------------------------------------
# MODEL
# ---------------------------------------------------

logger.info(f"Loading PCGClassifier with pretrained encoder...")

try:
    encoder = PCGEncoder()
    encoder.load_state_dict(torch.load(PRETRAINED_ENCODER, map_location="cpu"))
    model = PCGClassifier(encoder, num_classes=2).to(DEVICE)
    logger.info("✓ Model loaded successfully with pretrained encoder")
except RuntimeError as e:
    logger.error(f"Failed to load encoder weights: {e}")
    raise

# Initialize Focal Loss with alpha weights for binary classification
# alpha[0] = weight for Normal class, alpha[1] = weight for Murmur class
# Using balanced weights: alpha = 1 / (2 * class_frequency)
alpha = torch.tensor([0.8, 1.2]).to(DEVICE)  # Adjust based on class imbalance if needed
criterion = FocalLoss(alpha=alpha, gamma=2.0)
logger.info("✓ Focal Loss (gamma=2.0) initialized for balanced classification")

# Initialize history tracking
history = {
    "stage1": {"loss": [], "auc": [], "f1": [], "sens": [], "spec": [], "prec": []},
    "stage2": {"loss": [], "auc": [], "f1": [], "sens": [], "spec": [], "prec": []}
}

best_auc = 0

# ---------------------------------------------------
# EVALUATION FUNCTION (DETAILED)
# ---------------------------------------------------

def evaluate_detailed(model, loader, device, epoch, stage):
    model = model.to(device)
    model.eval()
    preds, targets, probs = [], [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            prob = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()

            probs.extend(prob)
            targets.extend(y.cpu().numpy())

    # ---------------- FIX: MOVE THRESHOLD HERE ----------------
    probs = np.array(probs)
    targets = np.array(targets)

    fpr, tpr, thresholds = roc_curve(targets, probs)
    optimal_idx = np.argmax(tpr - fpr)
    threshold = thresholds[optimal_idx]

    preds = (probs >= threshold).astype(int)

    # ---------------- METRICS ----------------
    auc = roc_auc_score(targets, probs)
    f1 = f1_score(targets, preds, zero_division=0)
    sens = recall_score(targets, preds, zero_division=0)
    prec = precision_score(targets, preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(targets, preds).ravel()
    spec = tn / (tn + fp + 1e-6)

    logger.info(f"[{stage}][Epoch {epoch}] AUC:{auc:.4f} F1:{f1:.4f} Sens:{sens:.4f} Spec:{spec:.4f} Thr:{threshold:.3f}")

    return auc, f1, sens, spec, prec, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ---------------------------------------------------
# TRAIN FUNCTION
# ---------------------------------------------------
gpu_aug = GPUSpecAugment().to(DEVICE)

def train(model, loader, optimizer, device):
    model.train()
    total_loss = 0

    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    for x, y in tqdm(loader, desc="Training"):
        x = x.to(device)

        # ---------------- MIXUP FIX ----------------
        if isinstance(y, tuple):
            y1, y2, lam = y
            y1 = y1.to(device)
            y2 = y2.to(device)
            lam = lam.to(device)
        else:
            y = y.to(device)

        # ---------------- GPU AUG ----------------
        x = gpu_aug(x)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model(x)

            # ---------------- MIXUP LOSS ----------------
            if isinstance(y, tuple):
                loss = lam * criterion(out, y1) + (1 - lam) * criterion(out, y2)
            else:
                loss = criterion(out, y)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)

# ---------------------------------------------------
# STAGE 1 — FROZEN ENCODER
# ---------------------------------------------------

logger.info("\n" + "="*70)
logger.info("STAGE 1: Training Classifier Head (Encoder Frozen)")
logger.info("="*70 + "\n")

model.freeze_encoder()
logger.info("✓ Encoder parameters frozen")

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR_STAGE1,
    weight_decay=1e-4
)

# FIX #2: Added LR scheduler (was missing)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS_STAGE1, eta_min=1e-5)
logger.info(f"✓ Cosine annealing scheduler initialized (T_max={EPOCHS_STAGE1})")

# FIX #5: Resume from checkpoint if available
start_epoch_s1 = 0
if os.path.exists(CHECKPOINT_STAGE1_PATH):
    logger.info("Resuming Stage 1 from checkpoint...")
    ckpt = torch.load(CHECKPOINT_STAGE1_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    best_auc = ckpt["best_auc"]
    start_epoch_s1 = ckpt["epoch"] + 1
    history = ckpt["history"]
    logger.info(f"✓ Resumed from epoch {start_epoch_s1}, best_auc={best_auc:.4f}")

# FIX #3: Early stopping mechanism
patience_counter_s1 = 0
best_auc_s1 = 0

for epoch in range(start_epoch_s1, EPOCHS_STAGE1):
    loss = train(model, train_loader, optimizer, DEVICE)
    
    # FIX #6: Explicit device assignment in evaluate
    auc, f1, sens, spec, prec, cm = evaluate_detailed(
        model, val_loader, DEVICE, epoch + 1, "Stage1"
    )
    
    # FIX #2: Apply scheduler step
    scheduler.step()
    
    # FIX #4: Track all metrics
    history["stage1"]["loss"].append(float(loss))
    history["stage1"]["auc"].append(float(auc))
    history["stage1"]["f1"].append(float(f1))
    history["stage1"]["sens"].append(float(sens))
    history["stage1"]["spec"].append(float(spec))
    history["stage1"]["prec"].append(float(prec))
    
    # Log with LR info
    current_lr = optimizer.param_groups[0]['lr']
    logger.info(
        f"[Stage1][Epoch {epoch+1}/{EPOCHS_STAGE1}] "
        f"Loss:{loss:.4f} AUC:{auc:.4f} F1:{f1:.4f} Sens:{sens:.4f} "
        f"LR:{current_lr:.2e}"
    )
    
    # FIX #3: Early stopping logic
    if auc > best_auc_s1:
        best_auc_s1 = auc
        best_auc = auc
        patience_counter_s1 = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        logger.info(f"✓ Best model saved (AUC: {auc:.4f})")
    else:
        patience_counter_s1 += 1
        logger.info(f"⚠ No improvement. Patience: {patience_counter_s1}/{PATIENCE}")
        
        if patience_counter_s1 >= PATIENCE:
            logger.info(f"Early stopping triggered at epoch {epoch+1}/{EPOCHS_STAGE1}")
            break
    
    # FIX #5: Save checkpoint every epoch
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_auc": best_auc,
        "history": history
    }, CHECKPOINT_STAGE1_PATH)

logger.info(f"\n✓ Stage 1 complete. Best AUC: {best_auc_s1:.4f}\n")

# ---------------------------------------------------
# STAGE 2 — FULL FINE-TUNE
# ---------------------------------------------------

logger.info("="*70)
logger.info("STAGE 2: Full Fine-Tuning (Encoder + Classifier)")
logger.info("="*70 + "\n")

model.unfreeze_encoder()
logger.info("✓ Encoder parameters unfrozen")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR_STAGE2,
    weight_decay=1e-4
)

# FIX #2: Added LR scheduler with different strategy for Stage 2
scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
logger.info(f"✓ Step LR scheduler initialized (step_size=10, gamma=0.5)")

# FIX #5: Resume from checkpoint if available
start_epoch_s2 = 0
if os.path.exists(CHECKPOINT_STAGE2_PATH):
    logger.info("Resuming Stage 2 from checkpoint...")
    ckpt = torch.load(CHECKPOINT_STAGE2_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    best_auc = ckpt["best_auc"]
    start_epoch_s2 = ckpt["epoch"] + 1
    history = ckpt["history"]
    logger.info(f"✓ Resumed from epoch {start_epoch_s2}, best_auc={best_auc:.4f}")

# FIX #3: Early stopping mechanism
patience_counter_s2 = 0
best_auc_s2 = best_auc_s1

for epoch in range(start_epoch_s2, EPOCHS_STAGE2):
    loss = train(model, train_loader, optimizer, DEVICE)
    
    # FIX #6: Explicit device assignment in evaluate
    auc, f1, sens, spec, prec, cm = evaluate_detailed(
        model, val_loader, DEVICE, epoch + 1, "Stage2"
    )
    
    # FIX #2: Apply scheduler step
    scheduler.step()
    
    # FIX #4: Track all metrics
    history["stage2"]["loss"].append(float(loss))
    history["stage2"]["auc"].append(float(auc))
    history["stage2"]["f1"].append(float(f1))
    history["stage2"]["sens"].append(float(sens))
    history["stage2"]["spec"].append(float(spec))
    history["stage2"]["prec"].append(float(prec))
    
    # Log with LR info
    current_lr = optimizer.param_groups[0]['lr']
    logger.info(
        f"[Stage2][Epoch {epoch+1}/{EPOCHS_STAGE2}] "
        f"Loss:{loss:.4f} AUC:{auc:.4f} F1:{f1:.4f} Sens:{sens:.4f} "
        f"LR:{current_lr:.2e}"
    )
    
    # FIX #3: Early stopping logic
    if auc > best_auc:
        best_auc = auc
        best_auc_s2 = auc
        patience_counter_s2 = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        logger.info(f"✓ Best model updated (AUC: {auc:.4f})")
    else:
        patience_counter_s2 += 1
        logger.info(f"⚠ No improvement. Patience: {patience_counter_s2}/{PATIENCE}")
        
        if patience_counter_s2 >= PATIENCE:
            logger.info(f"Early stopping triggered at epoch {epoch+1}/{EPOCHS_STAGE2}")
            break
    
    # FIX #5: Save checkpoint every epoch
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_auc": best_auc,
        "history": history
    }, CHECKPOINT_STAGE2_PATH)

logger.info(f"\n✓ Stage 2 complete. Best AUC: {best_auc_s2:.4f}\n")

# ---------------------------------------------------
# FIX #4: SAVE TRAINING HISTORY
# ---------------------------------------------------

with open(HISTORY_PATH, "w") as f:
    json.dump(history, f, indent=2)
logger.info(f"✓ Training history saved to {HISTORY_PATH}")

# ---------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------

logger.info("="*70)
logger.info("TRAINING COMPLETE")
logger.info("="*70)
logger.info(f"Best AUROC achieved: {best_auc:.4f}")
logger.info(f"Best model saved: {BEST_MODEL_PATH}")
logger.info(f"Training history saved: {HISTORY_PATH}")
logger.info(f"Checkpoints saved:")
logger.info(f"  - Stage 1: {CHECKPOINT_STAGE1_PATH}")
logger.info(f"  - Stage 2: {CHECKPOINT_STAGE2_PATH}")
logger.info("="*70)

logger.info("\nAll done!")

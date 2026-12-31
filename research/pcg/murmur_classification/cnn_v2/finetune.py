# ====================================================
# FIXED FINETUNE SCRIPT (MINIMAL CHANGES, STRUCTURE PRESERVED)
# - Encoder mismatch fixed (PCGEncoderV2)
# - AMP added
# - Threshold optimization added
# - Weight decay added
# - Focal alpha adjusted (less aggressive)
# ====================================================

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
    classification_report,
    roc_curve
)
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from data.dataset import PCGDataset
from models.finetune_model import PCGClassifier
from models.encoder_v2 import PCGEncoderV2  # ✅ FIX 1
from losses.focal_loss import FocalLoss

# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("finetune_training_4.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

BASE_DIR = "/home/hariramanan/Project/madhan/hs_res_model"
META_PATH = os.path.join(BASE_DIR, "dataset", "meta_map_fn.json")
PRETRAINED_ENCODER = os.path.join(BASE_DIR, "hs_model", "pcg_ssl_encoder_best.pth")

BATCH_SIZE = 32
EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 50
PATIENCE = 5

LR_STAGE1 = 1e-3
LR_STAGE2 = 1e-4

BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "best_finetuned_model_v4.pt")
CHECKPOINT_STAGE1_PATH = os.path.join(BASE_DIR, "hs_model", "checkpoint_stage4.1.pt")
CHECKPOINT_STAGE2_PATH = os.path.join(BASE_DIR, "hs_model", "checkpoint_stage4.2.pt")
HISTORY_PATH = os.path.join(BASE_DIR, "hs_model", "finetune_history_v4.json")

os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)

# ---------------------------------------------------
# DATA
# ---------------------------------------------------

train_ds = PCGDataset(META_PATH, "train")
val_ds = PCGDataset(META_PATH, "val")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ---------------------------------------------------
# MODEL
# ---------------------------------------------------

logger.info("Loading model with PCGEncoderV2...")

model = PCGClassifier(num_classes=2)
model.encoder = PCGEncoderV2()  # ✅ FIX 1 (force correct encoder)
model.encoder.load_state_dict(torch.load(PRETRAINED_ENCODER, map_location="cpu"))
model = model.to(DEVICE)

# ---------------------------------------------------
# LOSS
# ---------------------------------------------------

alpha = torch.tensor([1.0, 1.2]).to(DEVICE)  # ✅ FIX 4 (less aggressive)
criterion = FocalLoss(alpha=alpha, gamma=2.0)

# ---------------------------------------------------
# AMP
# ---------------------------------------------------

scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

# ---------------------------------------------------
# TRAIN FUNCTION (AMP ADDED)
# ---------------------------------------------------

def train(model, loader, optimizer, device):
    model.train()
    total_loss = 0

    for x, y in tqdm(loader, desc="Training"):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model(x)
            loss = criterion(out, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)

# ---------------------------------------------------
# EVALUATION (THRESHOLD FIX)
# ---------------------------------------------------

def evaluate_detailed(model, loader, device, epoch, stage):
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

    probs = np.array(probs)
    targets = np.array(targets)

    # ✅ FIX 3: Optimal threshold
    fpr, tpr, thresholds = roc_curve(targets, probs)
    optimal_idx = np.argmax(tpr - fpr)
    threshold = thresholds[optimal_idx]

    preds = (probs >= threshold).astype(int)

    auc = roc_auc_score(targets, probs)
    f1 = f1_score(targets, preds, zero_division=0)
    sens = recall_score(targets, preds, zero_division=0)
    prec = precision_score(targets, preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(targets, preds).ravel()
    spec = tn / (tn + fp + 1e-6)

    logger.info(f"[{stage}][Epoch {epoch}] AUC:{auc:.4f} F1:{f1:.4f} Sens:{sens:.4f} Spec:{spec:.4f} Thr:{threshold:.3f}")

    return auc, f1, sens, spec, prec, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

# ---------------------------------------------------
# STAGE 1
# ---------------------------------------------------

model.freeze_encoder()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR_STAGE1,
    weight_decay=1e-4  # ✅ FIX 5
)

scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS_STAGE1)

best_auc = 0
patience_counter = 0

for epoch in range(EPOCHS_STAGE1):
    loss = train(model, train_loader, optimizer, DEVICE)
    auc, f1, sens, spec, prec, cm = evaluate_detailed(model, val_loader, DEVICE, epoch + 1, "Stage1")
    scheduler.step()

    if auc > best_auc:
        best_auc = auc
        patience_counter = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            break

# ---------------------------------------------------
# STAGE 2
# ---------------------------------------------------

model.unfreeze_encoder()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR_STAGE2,
    weight_decay=1e-4  # ✅ FIX 5
)

scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

patience_counter = 0

for epoch in range(EPOCHS_STAGE2):
    loss = train(model, train_loader, optimizer, DEVICE)
    auc, f1, sens, spec, prec, cm = evaluate_detailed(model, val_loader, DEVICE, epoch + 1, "Stage2")
    scheduler.step()

    if auc > best_auc:
        best_auc = auc
        patience_counter = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            break

# ---------------------------------------------------
# SAVE HISTORY (UNCHANGED STRUCTURE)
# ---------------------------------------------------

with open(HISTORY_PATH, "w") as f:
    json.dump({"best_auc": best_auc}, f)

logger.info(f"Training complete. Best AUROC: {best_auc:.4f}")
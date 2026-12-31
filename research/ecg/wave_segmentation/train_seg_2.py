from pathlib import Path
import os
import time
import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from utils.config import CFG
from utils.metrics import SegmentationMetrics
from data.seg_dataset import build_loader
from models.seg_model import ECGSegmentationModel


# =====================================================
# LOGGER SETUP
# =====================================================

def setup_logger():
    os.makedirs("logs", exist_ok=True)

    logger = logging.getLogger("seg_trainer")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    if not logger.handlers:
        fh = logging.FileHandler("logs/train_seg_2_2.log")
        fh.setFormatter(formatter)

        ch = logging.StreamHandler()
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger


logger = setup_logger()


# =====================================================
# DEVICE
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_steps = CFG.seg_samples // CFG.batch_size
val_steps = CFG.val_samples // CFG.batch_size # smaller val set for faster feedback
base_dir = str(Path(__file__).resolve().parent)
checkpoint_dir = os.path.join(base_dir, "seg_checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, "seg_last_2_2.pt")
history_path = os.path.join(checkpoint_dir, "seg_history_2_2.json")
best_model_path = os.path.join(base_dir, "ecg_model", "best_segmentation_model_2_2.pt")

# =====================================================
# CHECKPOINT UTILS
# =====================================================

def save_checkpoint(state, path):
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None):
    checkpoint = torch.load(path, map_location="cpu")

    model.load_state_dict(checkpoint["model"])

    if optimizer and "optimizer" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
        except ValueError:
            logger.warning("Skipping optimizer restore (param groups changed)")

    start_epoch = checkpoint.get("epoch", 0) + 1
    best_iou = checkpoint.get("best_iou", 0)
    history = checkpoint.get("history", [])

    return start_epoch, best_iou, history


# =====================================================
# TRAIN FUNCTION
# =====================================================

def dice_loss_fn(logits, target, eps=1e-6):
    probs = torch.softmax(logits, dim=1)
    target_one_hot = F.one_hot(target.long(), num_classes=logits.shape[1]).permute(0, 2, 1).float()
    intersection = (probs * target_one_hot).sum(dim=2)
    union = probs.sum(dim=2) + target_one_hot.sum(dim=2)
    dice = (2 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def train():

    # ---------------- DATA ----------------
    train_loader = build_loader("train")
    val_loader = build_loader("val")

    # ---------------- MODEL ----------------
    model = ECGSegmentationModel(
        num_classes=CFG.num_classes,
        freeze_encoder=CFG.freeze_encoder
    ).to(device)

    # ---------------- OPTIMIZER ----------------
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CFG.head_lr,
        weight_decay=1e-4
    )

    # AMP scaler
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # ---------------- LOSS ----------------
    class_weights = torch.tensor([0.2, 1.5, 2.0, 1.5], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ---------------- STATE ----------------
    start_epoch = 0
    best_iou = 0
    history = []

    # ---------------- RESUME ----------------
    if os.path.exists(checkpoint_path):
        logger.info("Resuming training...")
        start_epoch, best_iou, history = load_checkpoint(
            checkpoint_path,
            model,
            optimizer
        )

    # ---------------- EARLY STOPPING ----------------
    patience = CFG.patience
    no_improve = 0
    encoder_unfrozen = False
    # =====================================================
    # TRAIN LOOP
    # =====================================================

    for epoch in range(start_epoch, CFG.epochs):
        # ---------------- UNFREEZE LOGIC ----------------
        if (epoch >= CFG.warmup_epochs) and (not encoder_unfrozen):

            logger.info("Unfreezing encoder with LR separation...")

            # unfreeze encoder
            for p in model.encoder.parameters():
                p.requires_grad = True

            encoder_params = list(model.encoder.parameters())
            head_module = getattr(model, "head", None)

            if head_module is not None:
                head_params = head_module.parameters()
            else:
                encoder_ids = set(id(p) for p in encoder_params)
                head_params = [p for p in model.parameters() if id(p) not in encoder_ids]

            optimizer = torch.optim.AdamW([
                {"params": encoder_params, "lr": CFG.encoder_lr},
                {"params": head_params, "lr": CFG.head_lr}
            ], weight_decay=1e-4)

            encoder_unfrozen = True
        epoch_start = time.time()
        model.train()

        total_loss = 0
        step_count = 0

        pbar = tqdm(
            enumerate(train_loader),
            total=train_steps,
            desc=f"Train Epoch {epoch}",
            dynamic_ncols=True,
            leave=False
        )

        # ---------------- TRAIN ----------------
        for step, (ecg, mask) in pbar:

            if step >= train_steps:
                break

            ecg = ecg.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits = model(ecg)
                ce_loss = criterion(logits, mask)
                dice_loss = dice_loss_fn(logits, mask)
                loss = 0.5 * ce_loss + 0.5 * dice_loss

            if not torch.isfinite(loss):
                logger.warning(f"Invalid loss at step {step} — skipping")
                continue

            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if not torch.isfinite(grad_norm):
                    logger.warning(f"NaN gradient at step {step} — skipping")
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    continue

                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if not torch.isfinite(grad_norm):
                    logger.warning(f"NaN gradient at step {step} — skipping")
                    optimizer.zero_grad(set_to_none=True)
                    continue

                optimizer.step()

            total_loss += loss.item()
            step_count += 1

            if step_count > 0:
                pbar.set_postfix({
                    "loss": f"{total_loss/step_count:.4f}"
                })

        # =====================================================
        # VALIDATION
        # =====================================================

        model.eval()

        metrics = SegmentationMetrics(
            num_classes=CFG.num_classes,
            qrs_class=CFG.qrs_class
        )

        val_pbar = tqdm(
            val_loader,
            total=val_steps,
            desc=f"Val Epoch {epoch}",
            dynamic_ncols=True,
            leave=False
        )

        with torch.no_grad():

            for step, (ecg, mask) in enumerate(val_pbar):

                ecg = ecg.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)

                logits = model(ecg)
                pred = torch.argmax(logits, dim=1)

                metrics.update(pred, mask)

                # ---- lightweight live feedback ----
                if step % 20 == 0:
                    val_pbar.set_postfix({
                        "processed": step
                    })

        # -------- FINAL METRICS --------
        results = metrics.compute()

        mean_iou = results["mean_iou"]
        qrs_f1 = results["qrs_f1"]
        boundary_error = results["boundary_error"]

        avg_loss = total_loss / max(step_count, 1)
        epoch_time = time.time() - epoch_start

        logger.info(
            f"[Epoch {epoch}] "
            f"Loss {avg_loss:.4f} | "
            f"IoU {mean_iou:.4f} | "
            f"QRS_F1 {qrs_f1:.4f} | "
            f"Boundary {boundary_error:.2f} | "
            f"Time {epoch_time:.1f}s"
        )

        # ---------------- HISTORY ----------------
        history.append({
            "epoch": epoch,
            "loss": avg_loss,
            "mean_iou": mean_iou,
            "qrs_f1": qrs_f1,
            "boundary_error": boundary_error,
            "time": epoch_time
        })

        # ---------------- BEST MODEL ----------------
        if mean_iou > best_iou:
            best_iou = mean_iou
            no_improve = 0

            torch.save(model.state_dict(), best_model_path)
            logger.info("✓ Best model saved")

        else:
            no_improve += 1

        # ---------------- CHECKPOINT ----------------
        save_checkpoint({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_iou": best_iou,
            "history": history
        }, checkpoint_path)

        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        # ---------------- EARLY STOP ----------------
        if no_improve >= patience:
            logger.info(f"Early stopping at epoch {epoch}")
            break

    logger.info("Training complete")


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    train()

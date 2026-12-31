from pathlib import Path
import os
import time
import json
import logging
import torch
import torch.nn as nn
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
        fh = logging.FileHandler("logs/train_seg_3.log")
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
checkpoint_path = os.path.join(checkpoint_dir, "seg_last_3.pt")
history_path = os.path.join(checkpoint_dir, "seg_history_3.json")
best_model_path = os.path.join(base_dir, "ecg_model", "best_segmentation_model_3.pt")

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
            logger.warning("Optimizer state mismatch — skipping optimizer restore")

    start_epoch = checkpoint.get("epoch", 0) + 1
    best_iou = checkpoint.get("best_iou", 0)
    history = checkpoint.get("history", [])

    return start_epoch, best_iou, history

def set_trainable_layers(model, layers_to_unfreeze):
    for name, param in model.encoder.named_parameters():
        param.requires_grad = False

        for layer in layers_to_unfreeze:
            if layer in name:
                param.requires_grad = True

# =====================================================
# TRAIN FUNCTION
# =====================================================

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
        lr=CFG.lr,
        weight_decay=1e-4
    )

    # ---------------- LOSS ----------------
    criterion = nn.CrossEntropyLoss()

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
    # TRAIN LOOP (GRADUAL UNFREEZE — FIXED & PRODUCTION SAFE)
    # =====================================================

    current_layers = []

    for epoch in range(start_epoch, CFG.epochs):

        # ---------------- GRADUAL UNFREEZE ----------------
        if epoch >= CFG.warmup_epochs:

            layers = []
            for e, l in CFG.unfreeze_schedule.items():
                if epoch >= e:
                    layers.extend(l)

            if layers and layers != current_layers:

                logger.info(f"Unfreezing layers: {layers}")

                set_trainable_layers(model, layers)
                current_layers = layers.copy()

                # rebuild optimizer ONLY when layers change
                encoder_params = []
                head_params = []

                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if "encoder" in name:
                        encoder_params.append(param)
                    else:
                        head_params.append(param)

                optimizer = torch.optim.AdamW(
                    [
                        {"params": encoder_params, "lr": CFG.encoder_lr},
                        {"params": head_params, "lr": CFG.head_lr},
                    ],
                    weight_decay=1e-4,
                )

        # ---------------- TRAIN ----------------
        epoch_start = time.time()
        model.train()

        total_loss = 0
        step_count = 0

        pbar = tqdm(
            enumerate(train_loader),
            total=train_steps,
            desc=f"Train Epoch {epoch}",
            dynamic_ncols=True,
            leave=False,
        )

        for step, (ecg, mask) in pbar:

            if step >= train_steps:
                break

            ecg = ecg.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            logits = model(ecg)
            loss = criterion(logits, mask)

            if not torch.isfinite(loss):
                logger.warning(f"Invalid loss at step {step} — skipping")
                continue

            optimizer.zero_grad(set_to_none=True)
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
                pbar.set_postfix({"loss": f"{total_loss/step_count:.4f}"})

        # ---------------- VALIDATION ----------------
        model.eval()

        metrics = SegmentationMetrics(
            num_classes=CFG.num_classes,
            qrs_class=CFG.qrs_class,
        )

        val_pbar = tqdm(
            val_loader,
            total=val_steps,
            desc=f"Val Epoch {epoch}",
            dynamic_ncols=True,
            leave=False,
        )

        with torch.no_grad():
            for step, (ecg, mask) in enumerate(val_pbar):

                ecg = ecg.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)

                logits = model(ecg)
                pred = torch.argmax(logits, dim=1)

                metrics.update(pred, mask)

                if step % 20 == 0:
                    val_pbar.set_postfix({"processed": step})

        # ---------------- METRICS ----------------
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
        history.append(
            {
                "epoch": epoch,
                "loss": avg_loss,
                "mean_iou": mean_iou,
                "qrs_f1": qrs_f1,
                "boundary_error": boundary_error,
                "time": epoch_time,
            }
        )

        # ---------------- BEST MODEL ----------------
        if mean_iou > best_iou:
            best_iou = mean_iou
            no_improve = 0

            torch.save(model.state_dict(), best_model_path)
            logger.info("✓ Best model saved")
        else:
            no_improve += 1

        # ---------------- CHECKPOINT ----------------
        save_checkpoint(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_iou": best_iou,
                "history": history,
            },
            checkpoint_path,
        )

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

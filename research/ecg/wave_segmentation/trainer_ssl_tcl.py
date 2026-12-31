# trainer_ssl_tcl.py

from pathlib import Path
import os
import glob
import json
import time
import logging

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from tqdm import tqdm

from utils.config import CFG
from data.ssl_dataset import build_loader
from models.ssl_model import SSLTCLModel
from losses.loss import info_nce_loss
from utils.tcl import build_tcl_views
from utils.augment import augment


# =====================================================
# PERFORMANCE SETTINGS
# =====================================================

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("ssl_tcl_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

patience = 5
no_improve_epochs = 0
min_delta = 1e-3

# =====================================================
# PATHS
# =====================================================
BASE_DIR = str(Path(__file__).resolve().parent)
CHECKPOINT_DIR = os.path.join(BASE_DIR, "ssl_checkpoints")
Output_DIR = os.path.join(BASE_DIR, "ecg_model")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(Output_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ssl_last.pt")
BEST_MODEL_PATH = os.path.join(Output_DIR, "best_ecg_encoder.pt")
HISTORY_PATH = os.path.join(CHECKPOINT_DIR, "history.json")
TRAIN_STEPS_PER_EPOCH = CFG.train_samples // CFG.batch_size

# =====================================================
# UTIL
# =====================================================

def sanitize(obj):
    if isinstance(obj, torch.Tensor):
        return obj.item()
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj

def extract_ecg(x):

    if isinstance(x, torch.Tensor):
        ecg = x

    elif isinstance(x, dict):
        ecg = next(iter(x.values()))

    elif isinstance(x, (list, tuple)):
        ecg = x[0]

    else:
        raise TypeError(f"Unsupported batch type: {type(x)}")

    # -------- FIX SHAPE --------
    if ecg.ndim == 2:        # (B, T)
        ecg = ecg.unsqueeze(1)   # → (B, 1, T)

    elif ecg.ndim == 1:      # (T,)
        ecg = ecg.unsqueeze(0).unsqueeze(0)  # → (1,1,T)

    return ecg
# =====================================================
# TRAIN
# =====================================================

def train():

    device = CFG.device

    logger.info("Building dataloader...")
    loader = build_loader()

    logger.info("Initializing model...")
    model = SSLTCLModel().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.lr,
        weight_decay=CFG.weight_decay,
        fused=True if device == "cuda" else False
    )

    # ---------------- SCHEDULER ----------------
    warmup_epochs = 3
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=(CFG.epochs - warmup_epochs))

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs]
    )

    # scaler = torch.amp.GradScaler("cuda")
    scaler = torch.amp.GradScaler("cuda", growth_interval=2000)

    best_loss = float("inf")
    start_epoch = 0
    history = []

    # ---------------- RESUME ----------------
    if os.path.exists(CHECKPOINT_PATH):
        logger.info("Resuming checkpoint...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])

        best_loss = ckpt["best_loss"]
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])

    # =====================================================
    # TRAIN LOOP
    # =====================================================

    for epoch in range(start_epoch, CFG.epochs):

        epoch_start_time = time.time()
        model.train()
        total_loss = 0
        total_grad_norm = 0
        step_count = 0

        start_time = time.time()

        total_steps = TRAIN_STEPS_PER_EPOCH

        pbar = tqdm(
            enumerate(loader),
            total=total_steps,
            desc=f"Epoch {epoch+1}/{CFG.epochs}",
            dynamic_ncols=True,
            leave=False
        )

        for step, x in pbar:

            if step >= total_steps:
                break

            x = extract_ecg(x).to(device, non_blocking=True)

            v1, v2 = build_tcl_views(x, CFG.crop_size)
            v1, v2 = augment(v1), augment(v2)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out1 = model(v1)
                out2 = model(v2)
                z1, z2 = out1["z"], out2["z"]
                loss = info_nce_loss(z1, z2, CFG.temperature)

            if not torch.isfinite(loss):
                logger.warning("Invalid loss — skipping batch")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)

            if not torch.isfinite(grad_norm):
                logger.warning("NaN gradient — skipping step")
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue

            scaler.step(optimizer)
            scaler.update()

            # ---- SAFE ACCUMULATION ----
            total_loss += loss.item()
            total_grad_norm += grad_norm.item()
            step_count += 1

            # ---- COLLAPSE ----
            if torch.isfinite(z1).all():
                std = z1.std(dim=0)
                collapse_score = (std < 0.01).float().mean()
            else:
                collapse_score = torch.tensor(1.0, device=z1.device)

            # ---- LOGGING ----
            if step_count % CFG.log_interval == 0:
                valid_steps = max(step_count, 1)
                lr = optimizer.param_groups[0]["lr"]

                logger.info(
                    f"Epoch {epoch} | Step {step_count} | "
                    f"Loss {total_loss/valid_steps:.4f} | "
                    f"Grad {grad_norm:.4f} | "
                    f"AvgGrad {total_grad_norm/valid_steps:.4f} | "
                    f"Collapse {collapse_score:.4f} | "
                    f"LR {lr:.6f}"
                )

            if step_count > 0:
                lr = optimizer.param_groups[0]["lr"]

                pbar.set_postfix({
                    "loss": f"{total_loss/step_count:.4f}",
                    "lr": f"{lr:.5f}",
                    "grad": f"{grad_norm:.2f}",
                    "col": f"{collapse_score:.2f}"
                })

        # ---------------- EPOCH END ----------------
        valid_steps = max(step_count, 1)

        avg_loss = total_loss / valid_steps
        avg_grad = total_grad_norm / valid_steps

        scheduler.step()

        epoch_time = time.time() - start_time

        logger.info(
                f"[Epoch {epoch}] Loss {avg_loss:.4f} | "
                f"Grad {avg_grad:.4f} | Time {epoch_time:.1f}s"
            )

        history.append({
            "epoch": epoch,
            "loss": avg_loss,
            "grad_norm": avg_grad
        })

        # ---------------- BEST MODEL ----------------
        if avg_loss < best_loss - min_delta:
            best_loss = avg_loss
            no_improve_epochs = 0

            torch.save(model.encoder.state_dict(), BEST_MODEL_PATH)
            logger.info("✓ Best encoder saved")

        else:
            no_improve_epochs += 1
        
        if no_improve_epochs >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break
        # ---------------- CHECKPOINT ----------------
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss,
            "history": history
        }, CHECKPOINT_PATH)

        with open(HISTORY_PATH, "w") as f:
            json.dump(sanitize(history), f, indent=2)

    logger.info("Training complete")


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":
    train()

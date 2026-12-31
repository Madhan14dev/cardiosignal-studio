from pathlib import Path
import os
import glob
import logging
import json
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from tqdm import tqdm

# PERFORMANCE
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

# IMPORTS
from data.Augmentation import GPUAugmentation
from data.ssl_dataset import build_ssl_dataset
from models.barlow_model import BarlowTwinsModel
from losses.barlow_loss import BarlowTwinsLoss

# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("ecg_ssl_training2.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 128
EPOCHS = 50
LR = 5e-5
PATIENCE = 7

TRAIN_SAMPLES = 1246576
TRAIN_STEPS_PER_EPOCH = TRAIN_SAMPLES // BATCH_SIZE
ACCUMULATION_STEPS = 1

BASE_DIR = str(Path(__file__).resolve().parent)
# TRAIN_DATASETS = ["longterm_af", "mitbih_af", "shdb_af", "mitbih_arrhythmia", "ptbxl", "paroxysmal_af"]
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoint")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ssl_last_checkpoint.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "ecg_model", "best_ecg_ssl_encoder.pt")
HISTORY_PATH = os.path.join(CHECKPOINT_DIR, "ssl_training_history.json")

TRAIN_DATASETS = ["mitbih_af", "shdb_af"]

# ---------------------------------------------------
# SHARD COLLECTION
# ---------------------------------------------------

def collect_shards():
    shards = []

    for ds in TRAIN_DATASETS:
        pattern = os.path.join(BASE_DIR, f"dataset/ecg_dataset_res_2/{ds}/train-*.tar")
        found = sorted(glob.glob(pattern))

        logger.info(f"{ds}: {len(found)} shards")
        shards.extend(found)

    if not shards:
        raise FileNotFoundError("No training shards found")

    return shards


# ---------------------------------------------------
# DATA LOADER
# ---------------------------------------------------

def build_loader(shards):

    dataset = build_ssl_dataset(shards)

    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=12,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    return loader


# ---------------------------------------------------
# UTILITY: GRADIENT MONITORING
# ---------------------------------------------------

def log_gradient_norms(model, logger):
    """Log gradient norms per layer to detect exploding/vanishing gradients"""
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    
    total_norm = total_norm ** 0.5
    return total_norm


# ---------------------------------------------------
# TRAINING
# ---------------------------------------------------

def train_ssl():

    logger.info("Collecting shards...")
    shards = collect_shards()

    logger.info("Building dataloader...")
    train_loader = build_loader(shards)

    logger.info("Initializing model...")
    model = BarlowTwinsModel().to(DEVICE)
    criterion = BarlowTwinsLoss(lambda_coeff = 0.01)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4,
        fused=True if DEVICE == "cuda" else False
    )

    warmup_epochs = 5
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=(EPOCHS - warmup_epochs))
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs]
    )
    gpu_augment = GPUAugmentation()
    scaler = torch.amp.GradScaler(enabled=False)

    best_loss = float("inf")
    patience_counter = 0
    start_epoch = 0

    history = []

    # ---------------- RESUME ----------------
    if os.path.exists(CHECKPOINT_PATH):
        logger.info("Resuming from checkpoint...")

        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])

        best_loss = ckpt["best_loss"]
        start_epoch = ckpt["epoch"] + 1
        patience_counter = ckpt["patience"]
        history = ckpt.get("history", [])

    def sanitize(obj):
        if isinstance(obj, torch.Tensor):
            return obj.item()
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj

    history = sanitize(history)

    # ---------------------------------------------------
    # TRAIN LOOP
    # ---------------------------------------------------

    for epoch in range(start_epoch, EPOCHS):

        model.train()
        total_loss = 0
        total_grad_norm = 0
        step_count = 0
        raw_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", total=TRAIN_STEPS_PER_EPOCH, smoothing=0.1)

        for step, raw_x in enumerate(pbar):
            
            if step == 0:
                criterion.step_count = 0

            # ---------------- DEVICE ----------------
            if isinstance(raw_x, dict):
                raw_x = raw_x[0]
            
            # Ensure shape is (B, 1, T)
            if raw_x.dim() == 2:
                raw_x = raw_x.unsqueeze(1)
            
            raw_x = raw_x.to(DEVICE, non_blocking=True)

            # ---------------- GENERATE VIEWS ----------------
            x1, x2 = gpu_augment(raw_x)
            
            # ---------------- FORWARD ----------------
            # Note: Do not zero_grad here if accumulating! Do it after the optimizer step.
            
            with torch.amp.autocast(device_type="cuda", enabled=False):
                z1, z2 = model(x1, x2)
                loss = criterion(z1, z2)

            std_per_dim = z1.std(dim=0)
            collapse_score = (std_per_dim < 0.01).float().mean()
            logger.info(f"Collapse score: {collapse_score.item():.4f}")

            c = torch.mm(z1.T, z2) / z1.size(0)
            diag = torch.diagonal(c)
            logger.info(f"Diag mean: {diag.mean().item():.4f}")
            # logger.info(f"z1 mean: {z1.mean().item():.4f}, std: {z1.std().item():.4f}")
            # logger.info(f"z2 mean: {z2.mean().item():.4f}, std: {z2.std().item():.4f}")

            # Scale loss for gradient accumulation
            loss = loss / ACCUMULATION_STEPS

            if torch.isnan(loss):
                logger.error(f"[FATAL] NaN loss at epoch {epoch}, step {step}")
                raise RuntimeError("NaN loss detected")

            if not torch.isfinite(loss):
                raise RuntimeError("Loss invalid BEFORE backward")

            # ---------------- BACKWARD ----------------
            scaler.scale(loss).backward()

            if not torch.isfinite(loss):
                raise RuntimeError("Loss exploded")
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError("Gradient NaN detected")

            # 1. ALWAYS track loss and steps (Outside the if-block)
            total_loss += (loss.item() * ACCUMULATION_STEPS) # Restore original loss value for accurate logging
            step_count += 1

            # 2. STEP OPTIMIZER ONLY on accumulation boundaries
            if step_count % ACCUMULATION_STEPS == 0:
                scaler.unscale_(optimizer)
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        if torch.isnan(p.grad).any():
                            logger.error(f"NaN gradient in {name}")
                            raise RuntimeError("Gradient NaN detected")
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                total_grad_norm += float(grad_norm)
            else:
                grad_norm = 0.0 # Or maintain the previous value for display

            # 3. Calculate rolling loss safely (step_count is guaranteed to be >= 1 here)
            rolling_loss = total_loss / step_count

            if step < 3:
                logger.info(f"  Step {step}: loss={loss.item() * ACCUMULATION_STEPS:.6f}, grad_norm={grad_norm:.6f}")

            pbar.set_postfix(loss=f"{rolling_loss:.4f}", grad_norm=f"{grad_norm:.4f}")

            if step >= TRAIN_STEPS_PER_EPOCH - 1:
                break

            if step_count > 0 and step_count % 5000 == 0:
                mid_ckpt_path = os.path.join(CHECKPOINT_DIR, "ssl_mid_epoch_backup.pt")
                torch.save({
                    "epoch": epoch,
                    "step": step_count,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                }, mid_ckpt_path)
                logger.info(f"Saved mid-epoch backup at step {step_count}")

        # ---------------- EPOCH METRICS ----------------
        if step_count == 0:
            logger.warning(f"Epoch {epoch+1}: No samples processed")
            continue

        avg_loss = total_loss / step_count
        
        # Calculate how many times the optimizer actually stepped
        optimizer_steps = max(1, step_count // ACCUMULATION_STEPS)
        avg_grad_norm = total_grad_norm / optimizer_steps

        scheduler.step()

        logger.info(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Avg Grad Norm: {avg_grad_norm:.6f}")

        history.append({
            "epoch": int(epoch),
            "loss": float(avg_loss),
            "grad_norm": float(avg_grad_norm)
        })

        # ---------------- BEST MODEL ----------------
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0

            torch.save(model.get_encoder().state_dict(), BEST_MODEL_PATH)
            logger.info(f"✓ Best encoder saved (loss={avg_loss:.4f})")

        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break

        # ---------------- CHECKPOINT ----------------
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss,
            "patience": patience_counter,
            "history": history
        }, CHECKPOINT_PATH)

        # ---------------- SAVE HISTORY ----------------
        with open(HISTORY_PATH, "w") as f:
            json.dump(sanitize(history), f, indent=2)

    logger.info("SSL Training Complete")


# ---------------------------------------------------
# RUN
# ---------------------------------------------------

if __name__ == "__main__":
    train_ssl()

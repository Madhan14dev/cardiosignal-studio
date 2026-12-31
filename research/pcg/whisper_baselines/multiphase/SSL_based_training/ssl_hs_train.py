import os
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Hardware Optimizations (Free speed boosts for Ampere+ GPUs)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

from models.simclr_model import SimCLRModel
from data.dataset_loader import get_dataset_by_split
from models.quartznet_encoder import QuartzNetEncoder
from data.ssl_databuild import SSLDataset
from data.gpu_augmentation import GPUPCGAugment
from losses.nt_xent import NTXentLoss

# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("ssl_training_v3.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CONFIG & HYPERPARAMETERS
# ---------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

BATCH_SIZE = 16
EPOCHS = 100
LR = 2e-4
PATIENCE = 7  # Early stopping patience

WINDOW_SEC = 1.0
SAMPLE_RATE = 2000
WINDOW_SIZE = int(WINDOW_SEC * SAMPLE_RATE)
BASE_DIR = "/home/hariramanan/Project/madhan/hs_model_dir_v3/hs_model_dir"
CHECKPOINT_PATH = os.path.join(BASE_DIR,"checkpoint","ssl_checkpoint_last_v3.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "ssl_pcg_encoder_best_v3.pt")

# ---------------------------------------------------
# DATA
# ---------------------------------------------------
def build_ssl_loader(audio_dir, meta, is_train=True):
    dataset = SSLDataset(
        audio_dir=audio_dir,
        meta=meta,
        window_sec=WINDOW_SEC,
        sr=SAMPLE_RATE,
        max_windows=2,
        normalize=True
    )
    
    if is_train:
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=4,             # Optimized for your CPU
            pin_memory=True,
            persistent_workers=True,   # Keeps workers alive between epochs
            prefetch_factor=2          # Preloads batches
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,             # Less aggressive for validation
            pin_memory=True
        )
        
    return loader

# ---------------------------------------------------
# TRAIN FUNCTION
# ---------------------------------------------------
def train_ssl(train_audio_dir, train_meta, val_audio_dir, val_meta):

    # 🔹 Data
    train_loader = build_ssl_loader(train_audio_dir, train_meta, is_train=True)
    val_loader = build_ssl_loader(val_audio_dir, val_meta, is_train=False)

    # 🔹 Model & Loss
    encoder = QuartzNetEncoder()
    model = SimCLRModel(encoder).to(DEVICE)
    criterion = NTXentLoss(temperature=0.1)

    # 🔹 Optimizer (using fused=True for faster execution on GPU)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LR, 
        weight_decay=1e-4, 
        fused=True if DEVICE == "cuda" else False
    )

    # 🔹 Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 🔹 GPU Augmentation
    augment = GPUPCGAugment(target_len=WINDOW_SIZE)

    # 🔹 Mixed Precision Scaler
    scaler = torch.cuda.amp.GradScaler() if DEVICE == "cuda" else None

    # 🔹 Resume State Variables
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    # 🔹 Resume Support
    if os.path.exists(CHECKPOINT_PATH):
        logger.info("Found existing checkpoint. Resuming training...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
            
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        patience_counter = checkpoint.get("patience_counter", 0)
        logger.info(f"Resumed successfully from epoch {start_epoch}")

    # ---------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------
    for ep in range(start_epoch, EPOCHS):

        model.train()
        total_train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{EPOCHS} [Train]")

        for batch in pbar:
            # batch: (B, W, T)
            B, W, T = batch.shape
            batch = batch.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            with torch.autocast(device_type=DEVICE, dtype=torch.float16 if DEVICE == "cuda" else torch.float32):
                # reshape back
                x = batch.view(B, W, 1, T)

                idx1 = torch.randint(0, W, (B,), device=DEVICE)
                idx2 = torch.randint(0, W, (B,), device=DEVICE)

                x1 = augment(x[torch.arange(B), idx1])
                x2 = augment(x[torch.arange(B), idx2])
                z1 = model(x1)
                z2 = model(x2)
                loss = criterion(z1, z2)

            # 🔥 Backward pass with Scaler
            if scaler:
                scaler.scale(loss).backward()
                # Unscale before clipping gradients
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            total_train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        avg_train_loss = total_train_loss / len(train_loader)
        scheduler.step()

        # ---------------------------------------------------
        # VALIDATION LOOP
        # ---------------------------------------------------
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {ep+1}/{EPOCHS} [Val]", leave=False):
                B, W, T = batch.shape
                batch = batch.to(DEVICE, non_blocking=True)
                with torch.autocast(device_type=DEVICE, dtype=torch.float16 if DEVICE == "cuda" else torch.float32):
                    x = batch.view(B, W, 1, T)
                    idx1 = torch.randint(0, W, (B,), device=DEVICE)
                    idx2 = torch.randint(0, W, (B,), device=DEVICE)

                    x1 = augment(x[torch.arange(B), idx1])
                    x2 = augment(x[torch.arange(B), idx2])
                    z1 = model(x1)
                    z2 = model(x2)
                    loss = criterion(z1, z2)

                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        logger.info(f"Epoch {ep+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # ---------------------------------------------------
        # EARLY STOPPING & SAVING
        # ---------------------------------------------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.encoder.state_dict(), BEST_MODEL_PATH)
            logger.info("Best SSL encoder saved")
        else:
            patience_counter += 1
            logger.info(f"No improvement ({patience_counter}/{PATIENCE})")

            if patience_counter >= PATIENCE:
                logger.info("Early stopping triggered. Training complete.")
                break

        # Save robust checkpoint every epoch
        checkpoint_data = {
            "epoch": ep,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter
        }
        if scaler:
            checkpoint_data["scaler"] = scaler.state_dict()
            
        torch.save(checkpoint_data, CHECKPOINT_PATH)

    logger.info("SSL Phase 1 Training Complete.")

if __name__ == "__main__":
    # Load dataset splits
    from config import AUDIO_DIR, SPLIT_JSON
    
    # NOTE: If your split functions are in another file (e.g., utils.py), import them here:
    # from utils import get_dataset_by_split
    
    logger.info("Loading dataset splits...")

    # 1. Load Data Splits using your custom function
    train_meta = get_dataset_by_split("train", SPLIT_JSON)
    val_meta   = get_dataset_by_split("val", SPLIT_JSON)
    test_meta  = get_dataset_by_split("test", SPLIT_JSON)

    logger.info(f"Train files: {len(train_meta)}")
    logger.info(f"Val files:   {len(val_meta)}")
    logger.info(f"Test files:  {len(test_meta)}")

    # 2. Launch Training
    if len(train_meta) == 0 or len(val_meta) == 0:
        logger.error("Train or Val metadata is empty. Check your SPLIT_JSON structure.")
    else:
        train_ssl(
            train_audio_dir=AUDIO_DIR,
            train_meta=train_meta,
            val_audio_dir=AUDIO_DIR,
            val_meta=val_meta
        )
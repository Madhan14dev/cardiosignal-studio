from pathlib import Path
import os
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Hardware Optimizations (Free speed boosts for Ampere+ GPUs)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

# Updated Model and Loss imports
from models.barlowtwins_model import BarlowTwins
from losses.barlowtwins_loss import BarlowTwinsLoss
from data.dataset_loader import get_dataset_by_split
from models.quartznet_encoder import QuartzNetEncoder
from data.ssl_databuild import SSLDataset
from data.gpu_augmentation import GPUPCGAugment

# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("ssl_barlow_training_v4.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CONFIG & HYPERPARAMETERS
# ---------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

# Barlow Twins is more stable at small batch sizes than SimCLR
BATCH_SIZE = 8  
EPOCHS = 100
LR = 3e-4  # Slightly higher LR is common for Barlow Twins
PATIENCE = 7 

WINDOW_SEC = 15.0 # Updated to your 15s chunks
SAMPLE_RATE = 2000
WINDOW_SIZE = int(WINDOW_SEC * SAMPLE_RATE) # 30,000 samples
BASE_DIR = str(Path(__file__).resolve().parents[1])
CHECKPOINT_PATH = os.path.join(BASE_DIR,"checkpoint","ssl_barlow_last_v4.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "barlow_pcg_encoder_best_v4.pt")

# ---------------------------------------------------
# DATA
# ---------------------------------------------------
def build_ssl_loader(audio_dir, meta, is_train=True):
    dataset = SSLDataset(
        audio_dir=audio_dir,
        meta=meta,
        sr=SAMPLE_RATE,
        window_sec=WINDOW_SEC,
        normalize=True
    )
    
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=is_train,
        num_workers=4 if is_train else 2,
        pin_memory=True,
        persistent_workers=True if is_train else False,
        prefetch_factor=2 if is_train else None
    )
    return loader

# ---------------------------------------------------
# TRAIN FUNCTION
# ---------------------------------------------------
def train_ssl(train_audio_dir, train_meta, val_audio_dir, val_meta):

    # 🔹 Data
    train_loader = build_ssl_loader(train_audio_dir, train_meta, is_train=True)
    val_loader = build_ssl_loader(val_audio_dir, val_meta, is_train=False)

    # 🔹 Model & Loss (Updated for Barlow Twins)
    encoder = QuartzNetEncoder()
    model = BarlowTwins(encoder).to(DEVICE)
    criterion = BarlowTwinsLoss(lambd=0.0051)

    # 🔹 Optimizer 
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LR, 
        weight_decay=1e-4, 
        fused=True if DEVICE == "cuda" else False
    )

    # 🔹 Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 🔹 GPU Augmentation (Supports 30k sample windows)
    augment = GPUPCGAugment(target_len=WINDOW_SIZE)

    # 🔹 Mixed Precision Scaler
    scaler = torch.amp.GradScaler(device="cuda", enabled=DEVICE=="cuda") 

    # 🔹 Resume Support
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    if os.path.exists(CHECKPOINT_PATH):
        logger.info("Resuming training from checkpoint...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        patience_counter = checkpoint.get("patience_counter", 0)

    # ---------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------
    for ep in range(start_epoch, EPOCHS):
        model.train()
        total_train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{EPOCHS} [Train]")

        for batch in pbar:
            # batch: (B, 1, 30000)
            x = batch.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            use_amp = DEVICE == "cuda"

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                # Barlow Twins requires two different augmented views of the SAME batch
                x1 = augment(x)
                x2 = augment(x)
                
                z1, z2 = model(x1, x2)
                loss = criterion(z1, z2)

            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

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
                x = batch.to(DEVICE, non_blocking=True)
                use_amp = DEVICE == "cuda"

                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    v1, v2 = augment(x), augment(x)
                    z1, z2 = model(v1, v2)
                    loss = criterion(z1, z2)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        logger.info(f"Epoch {ep+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # Save only the encoder state dict to meet 50MB limit
            torch.save(model.encoder.state_dict(), BEST_MODEL_PATH)
            logger.info("Best Barlow Twins encoder saved.")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                logger.info("Early stopping triggered.")
                break

        torch.save({
            "epoch": ep,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "scaler": scaler.state_dict() if scaler else None
        }, CHECKPOINT_PATH)

if __name__ == "__main__":
    from config import AUDIO_DIR, SPLIT_JSON
    logger.info("Loading PCG dataset splits...")
    train_meta = get_dataset_by_split("train", SPLIT_JSON)
    val_meta   = get_dataset_by_split("val", SPLIT_JSON)
    
    if len(train_meta) == 0 or len(val_meta) == 0:
        logger.error("Dataset empty. Check your SPLIT_JSON.")
    else:
        train_ssl(AUDIO_DIR, train_meta, AUDIO_DIR, val_meta)

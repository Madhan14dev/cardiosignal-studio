from pathlib import Path
import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Performance optimizations

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

# NEW PIPELINE IMPORTS
from utils.gpu_augment import GPUSpecAugment
from models.cnn_encoder import PCGEncoder
from data.ssl_dataset import PCGSSLData
from models.ssl_model import BarlowModel
from losses.barlow_loss import BarlowTwinsLoss

# ---------------------------------------------------

# LOGGING

# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("ssl_barlow_training_cnn_v2.log"),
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

BATCH_SIZE = 128
EPOCHS = 50
LR = 1e-3
PATIENCE = 7

CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoint", "checkpoint_ssl_cnn_v2.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "pcg_ssl_encoder_best_cnn_v2.pth")
gpu_aug = GPUSpecAugment().to(DEVICE)
# ---------------------------------------------------

# DATA

# ---------------------------------------------------

def build_loader(meta_path, shuffle=True):
    dataset = PCGSSLData(meta_path)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    return loader

# ---------------------------------------------------

# TRAIN FUNCTION

# ---------------------------------------------------

def train_ssl():

    train_loader = build_loader(META_PATH, shuffle=True)

    model = BarlowModel(encoder=PCGEncoder(), proj_dim=128).to(DEVICE)
    criterion = BarlowTwinsLoss(lambda_coeff=5e-3)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4,
        fused=True if DEVICE == "cuda" else False
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE=="cuda"))

    best_loss = float("inf")
    patience_counter = 0
    start_epoch = 0

    # Resume support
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

    # ---------------------------------------------------
    # TRAIN LOOP
    # ---------------------------------------------------
    for epoch in range(start_epoch, EPOCHS):

        model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for x1, x2 in pbar:
            x1, x2 = x1.to(DEVICE), x2.to(DEVICE)

            # gpu_aug is a custom augmentation module that applies SpecAugment on the GPU for efficiency
            x1 = gpu_aug(x1)
            x2 = gpu_aug(x2)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")):
                z1 = model(x1)
                z2 = model(x2)
                loss = criterion(z1, z2)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        scheduler.step()

        logger.info(f"Epoch {epoch+1} | SSL Loss: {avg_loss:.4f}")

        # ---------------------------------------------------
        # CHECKPOINTING
        # ---------------------------------------------------
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0

            torch.save(model.encoder.state_dict(), BEST_MODEL_PATH)
            logger.info("Best encoder saved.")

        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                logger.info("Early stopping triggered.")
                break

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss,
            "patience": patience_counter
        }, CHECKPOINT_PATH)

# ---------------------------------------------------

# RUN

# ---------------------------------------------------

if __name__ == "__main__":
    train_ssl()

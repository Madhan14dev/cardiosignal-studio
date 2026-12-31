############################################################
# PHASE 1 TRAINING (
############################################################

from pathlib import Path
import glob
import torch
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
import logging
from tqdm import tqdm
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data.phase1_dataloader import create_phase1_loader
from models.quartznet_encoder import QuartzNetEncoder
from models.barlowtwins_model import BarlowTwinsModel
from losses.barlowtwins_loss import BarlowTwinsLoss
from utils.gpu_augmenter import GPUAugmenter
from utils.lr_scheduler import create_scheduler_with_warmup

############################################################
# LOGGING
############################################################
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/phase1_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

############################################################
# CONFIG
############################################################
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")
augmenter = GPUAugmenter().to(device)
BASE_DIR = str(Path(__file__).resolve().parents[1])
WDS_DIR = os.path.join(BASE_DIR, "datasets/ecg_dataset_v1")

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
ENCODER_SAVE_PATH = os.path.join(BASE_DIR, "model", "ecg_encoder.pt")
RESUME_PATH = os.path.join(CHECKPOINT_DIR, "barlowtwins_last.pt")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(ENCODER_SAVE_PATH), exist_ok=True)

############################################################
# HYPERPARAMETERS (OPTIMIZED)
############################################################
BATCH_SIZE = 256
ACCUMULATION_STEPS = 1
EPOCHS = 100
WARMUP_EPOCHS = 5
LR = 3e-4
LAMBDA = 0.0051
PATIENCE = 10  

############################################################
# ESTIMATE STEPS
############################################################
def estimate_steps(base_dir):
    total_shards = 0
    target_datasets = ['mitbih_af', 'paroxysmal_af', 'shdb_af', 'ptbxl', 'mitbih_arrhythmia', 'longterm_af']
    for ds in target_datasets:
        shards = glob.glob(os.path.join(base_dir, ds, "train-*.tar"))
        total_shards += len(shards)

    total_samples = total_shards * 4096
    return total_samples // BATCH_SIZE

STEPS_PER_EPOCH = estimate_steps(WDS_DIR)
logger.info(f"Steps per epoch: {STEPS_PER_EPOCH}")

TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH
WARMUP_STEPS = int(0.1 * TOTAL_STEPS)  # 10% warmup

############################################################
# DATALOADER
############################################################
train_loader = create_phase1_loader(
    WDS_DIR, split="train", batch_size=BATCH_SIZE, num_workers=12
)

val_loader = create_phase1_loader(
    WDS_DIR, split="val", batch_size=BATCH_SIZE, num_workers=12
)

############################################################
# MODEL
############################################################
encoder = QuartzNetEncoder()
model = BarlowTwinsModel(encoder).to(device)

criterion = BarlowTwinsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-6,              # IMPORTANT: start low for warmup
    weight_decay=1e-4,
    fused=True            # if supported (CUDA 11.8+)
)

############################################################
# SCHEDULER (WARMUP + COSINE)
############################################################
scheduler = create_scheduler_with_warmup(
    optimizer,
    warmup_steps=WARMUP_STEPS,
    total_steps=TOTAL_STEPS,
    lr_init=1e-6,
    lr_max=LR
)

############################################################
# MIXED PRECISION
############################################################
scaler = torch.amp.GradScaler('cuda')

############################################################
# RESUME SUPPORT
############################################################
start_epoch = 0
best_val_loss = float("inf")
patience_counter = 0

if os.path.exists(RESUME_PATH):
    logger.info("Resuming from checkpoint...")

    checkpoint = torch.load(RESUME_PATH, map_location=device)

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])

    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint["best_val_loss"]
    patience_counter = checkpoint.get("patience_counter", 0)

    logger.info(f"Resumed from epoch {start_epoch}")

############################################################
# SAVE FUNCTION
############################################################
def save_checkpoint(epoch, best_val_loss, patience_counter):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter
    }, RESUME_PATH)

############################################################
# TRAIN LOOP
############################################################
global_step = 0  # IMPORTANT

for epoch in range(start_epoch, EPOCHS):

    model.train()
    optimizer.zero_grad() 
    total_train_loss = 0
    train_batches = 0

    loop = tqdm(train_loader,
                total=STEPS_PER_EPOCH,
                desc=f"Epoch {epoch+1}/{EPOCHS}")

    for batch in loop:

        if train_batches >= STEPS_PER_EPOCH:
            break

        ecg = batch[0] if isinstance(batch, (list, tuple)) else batch
        ecg = ecg.to(device, non_blocking=True)

        # No clone (faster)
        x1 = augmenter(ecg)
        x2 = augmenter(ecg)

        # bfloat16 autocast (better stability)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z1 = model(x1)
            z2 = model(x2)

            z1 = torch.nn.functional.normalize(z1, dim=1)
            z2 = torch.nn.functional.normalize(z2, dim=1)

            loss = criterion(z1, z2)
            loss = loss / ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        if (train_batches + 1) % ACCUMULATION_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # CRITICAL: STEP SCHEDULER PER BATCH
            scheduler.step()
            global_step += 1

        total_train_loss += loss.item() * ACCUMULATION_STEPS
        train_batches += 1

        # Show LR (debug + monitoring)
        current_lr = optimizer.param_groups[0]['lr']
        loop.set_postfix(loss=loss.item(), lr=f"{current_lr:.2e}")

    # Handle edge case: if last batch doesn't hit accumulation boundary
    if (train_batches % ACCUMULATION_STEPS) != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        scheduler.step()

    avg_train_loss = total_train_loss / train_batches if train_batches > 0 else 0

    ########################################################
    # VALIDATION
    ########################################################
    model.eval()
    total_val_loss = 0
    val_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            ecg = batch[0] if isinstance(batch, (list, tuple)) else batch
            ecg = ecg.to(device, non_blocking=True)

            v1 = augmenter(ecg)
            v2 = augmenter(ecg)
            
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z1 = model(v1)
                z2 = model(v2)
                z1 = torch.nn.functional.normalize(z1, dim=1)
                z2 = torch.nn.functional.normalize(z2, dim=1)
                loss = criterion(z1, z2)

            total_val_loss += loss.item()
            val_batches += 1

    avg_val_loss = total_val_loss / val_batches if val_batches > 0 else 0

    logger.info(f"Epoch {epoch+1}: Train={avg_train_loss:.4f} | Val={avg_val_loss:.4f}")

    ########################################################
    # SAVE BEST MODEL
    ########################################################
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0

        torch.save(model.state_dict(),
                os.path.join(CHECKPOINT_DIR, "simclr_best.pt"))

        torch.save(model.encoder.state_dict(), ENCODER_SAVE_PATH)

        logger.info("Best model saved")

    else:
        patience_counter += 1
        logger.info(f"No improvement ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            logger.info("Early stopping triggered")
            break

    ########################################################
    # SAVE RESUME CHECKPOINT
    ########################################################
    save_checkpoint(epoch, best_val_loss, patience_counter)

############################################################
# DONE
############################################################
logger.info("Phase 1 Training Complete")

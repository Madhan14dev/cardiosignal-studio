from pathlib import Path
import os
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Hardware Optimizations
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

from models.simclr_model import SimCLRModel
from losses.nt_xent import NTXentLoss
from data.dataset_loader import get_dataset_by_split
from models.quartznet_encoder import QuartzNetEncoder
from data.ssl_databuild import SSLDataset
from data.gpu_augmentation import GPUPCGAugment
from utilis.metrics import compute_ssl_metrics, compute_score

# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/ssl_simclr_training_v3.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CONFIG & HYPERPARAMETERS
# ---------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

BATCH_SIZE = 8
EPOCHS = 50
LR = 3e-4
PATIENCE = 5
ACCUMULATION_STEPS = 8
WINDOW_SEC = 15.0
SAMPLE_RATE = 2000
WINDOW_SIZE = int(WINDOW_SEC * SAMPLE_RATE) # 30,000 samples
BASE_DIR = str(Path(__file__).resolve().parent)
CHECKPOINT_PATH = os.path.join(BASE_DIR,"checkpoint","ssl_simclr_last_v3.pt")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "ssl_pcg_encoder_best_v3.pt")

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
        num_workers=8 if is_train else 4,
        pin_memory=True,
        persistent_workers=True if is_train else False,
        prefetch_factor=4 if is_train else None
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

    # 🔹 Optimizer 
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LR, 
        weight_decay=1e-4, 
        fused=True if DEVICE == "cuda" else False
    )

    # 🔹 Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 🔹 GPU Augmentation (Tuned for 30k sample windows)
    augment = GPUPCGAugment(target_len=WINDOW_SIZE, sr=SAMPLE_RATE).to(DEVICE)

    # 🔹 Mixed Precision Scaler
    scaler = torch.amp.GradScaler(device="cuda", enabled=DEVICE=="cuda") 

    # 🔹 Resume Support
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

    # 🔹 Model Saving Strategy
    best_score = -float("inf")
    TOP_K = 3
    top_models = []

    # ---------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------
    for ep in range(start_epoch, EPOCHS):
        model.train()
        total_train_loss = 0.0
        train_metrics = {"pos_sim": 0.0, "neg_sim": 0.0, "std": 0.0}
        pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{EPOCHS} [Train]")

        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar):
            # batch: (B, 1, 30000)
            x = batch.to(DEVICE, non_blocking=True)
            
            use_amp = DEVICE == "cuda"

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                # SimCLR requires two different augmented views for contrastive comparison
                x1 = augment(x)
                x2 = augment(x)
                
                z1 = model(x1)
                z2 = model(x2)
                loss = criterion(z1, z2) / ACCUMULATION_STEPS

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % ACCUMULATION_STEPS == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)

            # 🔹 Compute metrics for monitoring
            metrics = compute_ssl_metrics(z1.detach(), z2.detach())
            train_metrics["pos_sim"] += metrics["pos_sim"]
            train_metrics["neg_sim"] += metrics["neg_sim"]
            train_metrics["std"] += metrics["std"]

            total_train_loss += loss.item() * ACCUMULATION_STEPS
            pbar.set_postfix(
                loss=f"{loss.item() * ACCUMULATION_STEPS:.4f}",
                pos=f"{metrics['pos_sim']:.3f}",
                neg=f"{metrics['neg_sim']:.3f}",
                std=f"{metrics['std']:.3f}"
            )

            del x, x1, x2, z1, z2, loss
            torch.cuda.empty_cache()

        # Average training metrics
        num_batches = len(train_loader)
        train_metrics["pos_sim"] /= num_batches
        train_metrics["neg_sim"] /= num_batches
        train_metrics["std"] /= num_batches

        avg_train_loss = total_train_loss / len(train_loader)
        scheduler.step()

        # ---------------------------------------------------
        # VALIDATION LOOP
        # ---------------------------------------------------
        model.eval()
        total_val_loss = 0.0
        val_metrics = {"pos_sim": 0.0, "neg_sim": 0.0, "std": 0.0}
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {ep+1}/{EPOCHS} [Val]", leave=False):
                x = batch.to(DEVICE, non_blocking=True)
                use_amp = DEVICE == "cuda"

                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    v1, v2 = augment(x), augment(x)
                    z1 = model(v1)
                    z2 = model(v2)
                    loss = criterion(z1, z2)
                total_val_loss += loss.item()
                
                # 🔹 Accumulate validation metrics
                metrics = compute_ssl_metrics(z1.detach(), z2.detach())
                val_metrics["pos_sim"] += metrics["pos_sim"]
                val_metrics["neg_sim"] += metrics["neg_sim"]
                val_metrics["std"] += metrics["std"]

        avg_val_loss = total_val_loss / len(val_loader)
        
        # Average validation metrics
        num_val_batches = len(val_loader)
        val_metrics["pos_sim"] /= num_val_batches
        val_metrics["neg_sim"] /= num_val_batches
        val_metrics["std"] /= num_val_batches
        
        logger.info(
            f"Epoch {ep+1} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"PosSim: {val_metrics['pos_sim']:.3f} | "
            f"NegSim: {val_metrics['neg_sim']:.3f} | "
            f"Std: {val_metrics['std']:.3f}"
        )

        # ---------------------------------------------------
        # SAVING & EARLY STOPPING
        # ---------------------------------------------------
        # 🔥 HARD CONSTRAINT: Skip if embedding collapse detected
        if val_metrics["std"] < 0.3:
            logger.warning(f"Skipping save → embedding collapse detected (std={val_metrics['std']:.3f})")
        else:
            # 🔹 Compute composite score (validation metrics)
            score = compute_score(val_metrics)
            
            if score > best_score:
                best_score = score
                patience_counter = 0
                
                # Save encoder state dict for Phase 2 Transfer Learning
                torch.save(model.encoder.state_dict(), BEST_MODEL_PATH)
                logger.info(f"New BEST model saved (score={score:.4f})")
                
                # Track for top-K system
                import glob
                checkpoint_file = os.path.join(BASE_DIR, "hs_model", f"ssl_pcg_encoder_score{score:.4f}_ep{ep+1}.pt")
                top_models.append((score, checkpoint_file))
                top_models = sorted(top_models, key=lambda x: x[0], reverse=True)[:TOP_K]
                
                # Clean up old models outside top-K
                all_models = glob.glob(os.path.join(BASE_DIR, "hs_model", "ssl_pcg_encoder_score*.pt"))
                for model_path in all_models:
                    if not any(score_path == model_path for _, score_path in top_models):
                        try:
                            os.remove(model_path)
                            logger.info(f"Removed old model: {model_path}")
                        except:
                            pass
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    logger.info("Early stopping triggered.")
                    break

        # Save standard checkpoint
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
    from utilis.config import AUDIO_DIR, SPLIT_JSON
    logger.info("Loading PCG dataset splits for SimCLR...")
    train_meta = get_dataset_by_split("train", SPLIT_JSON)
    val_meta   = get_dataset_by_split("val", SPLIT_JSON)
    
    if len(train_meta) == 0 or len(val_meta) == 0:
        logger.error("Dataset empty. Check paths in config.py.")
    else:
        train_ssl(AUDIO_DIR, train_meta, AUDIO_DIR, val_meta)

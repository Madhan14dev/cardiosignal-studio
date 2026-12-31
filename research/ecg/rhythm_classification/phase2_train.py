from pathlib import Path
import os
import glob
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
import logging
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, confusion_matrix
from torch.utils.data import DataLoader

############################################################
# REPRODUCIBILITY SETUP
############################################################
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

set_seed(42)

############################################################
# LOGGING SETUP
############################################################
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/phase2_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

############################################################
# CONFIGURATION
############################################################
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

BASE_DIR = str(Path(__file__).resolve().parent)
WDS_DIR = os.path.join(BASE_DIR, "datasets/ecg_dataset_v1")
MODEL_CHECKPOINT = os.path.join(BASE_DIR, "model", "ecg_encoder.pt")
SAVE_DIR = os.path.join(BASE_DIR, "checkpoints", "phase2")
os.makedirs(SAVE_DIR, exist_ok=True)
best_model_path = os.path.join(BASE_DIR, "model", "best_ecg_model_ecg_cfc.pt")
# Hyperparameters
BATCH_SIZE = 128
NUM_EPOCHS = 50
INITIAL_LR = 2e-4
WARMUP_EPOCHS = 5
PATIENCE = 10
NUM_WORKERS = 8
USE_CLASS_WEIGHTS = True  
LABEL_SMOOTHING = 0.05  # Lower for medical task

############################################################
# WEIGHT COMPUTATION
############################################################

def get_class_weights(device):
    """
    Precomputed from full dataset distribution
    Train:
    {0: 2192653, 1: 749685, 2: 392318}
    """
    counts = torch.tensor([2192653, 749685, 392318], dtype=torch.float32)
    
    total = counts.sum()
    num_classes = len(counts)
    
    weights = total / (num_classes * counts)
    
    # Normalize for stability
    weights = weights / weights.mean()
    
    for i, w in enumerate(weights):
        logger.info(f"  Class {i}: weight = {w:.4f}")
    
    return weights.to(device)

############################################################
# ESTIMATE STEPS 
############################################################
def estimate_steps(base_dir, split="train", batch_size=BATCH_SIZE):
    target_datasets = ['mitbih_af', 'paroxysmal_af', 'shdb_af', 'ptbxl', 'mitbih_arrhythmia', 'longterm_af']
    total_shards = 0
    for ds in target_datasets:
        shards = glob.glob(os.path.join(base_dir, ds, f"{split}-*.tar"))
        total_shards += len(shards)
    total_samples = total_shards * 4096
    return total_samples // batch_size

STEPS_PER_EPOCH = estimate_steps(WDS_DIR, split="train", batch_size=BATCH_SIZE)
VAL_STEPS = estimate_steps(WDS_DIR, split="val", batch_size=BATCH_SIZE)

logger.info(f"Steps per epoch (Train): {STEPS_PER_EPOCH}")
logger.info(f"Steps per epoch (Val): {VAL_STEPS}")

############################################################
# TRAINER CLASS
############################################################
class Phase2Trainer:
    def __init__(self, encoder, classifier, train_loader, val_loader, device, save_dir, steps_per_epoch, val_steps):
        self.encoder = encoder.to(device)
        self.classifier = classifier.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = save_dir
        self.steps_per_epoch = steps_per_epoch
        self.val_steps = val_steps
        
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        
        # Freeze encoder initially for stage 1
        for p in self.encoder.parameters():
            p.requires_grad = False
        logger.info("Encoder parameters frozen for initial training stage")
        
    def setup_loss_and_optimizer(self, use_class_weights=True):
        if use_class_weights:
            logger.info("[*] Using precomputed class weights...")
            class_weights = get_class_weights(self.device)
            self.criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=LABEL_SMOOTHING)
            logger.info("Using Focal Loss with class weights and label smoothing")
        else:
            self.criterion = FocalLoss(alpha=None, gamma=2.0, label_smoothing=LABEL_SMOOTHING)
            logger.info("Using Focal Loss with label smoothing (no weighting)")
        
        # Create optimizer once with discriminative learning rates
        # Encoder: 1e-5 (conservative, pretrained) | Classifier: 1e-4 (faster learning)
        encoder_params = list(self.encoder.parameters())
        encoder_param_ids = {id(p) for p in encoder_params}
        head_params = [p for p in self.classifier.parameters() if id(p) not in encoder_param_ids]

        self.optimizer = torch.optim.AdamW([
            {"params": encoder_params, "lr": 1e-5},
            {"params": head_params, "lr": 1e-4}
        ], weight_decay=1e-4)
        
        self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS
        )
        self.cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer, schedulers=[self.warmup_scheduler, self.cosine_scheduler], milestones=[WARMUP_EPOCHS]
        )
        logger.info("Optimizer and scheduler initialized with discriminative LRs (Encoder 1e-5, Classifier 1e-4)")
    
    def unfreeze_encoder(self):
        """Unfreeze encoder parameters for stage 2 fine-tuning."""
        for p in self.encoder.parameters():
            p.requires_grad = True
        logger.info("Encoder parameters unfrozen for stage 2")

    def validate_batch(self, signals, rr, labels, rr_lengths=None):
        self.encoder.eval()
        self.classifier.eval()
        
        with torch.no_grad():
            if rr_lengths is not None:
                logits = self.classifier(signals, rr, rr_lengths)
            else:
                logits = self.classifier(signals, rr)
            
            loss = self.criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            accuracy = torch.mean((preds == labels).float()).item()
            
        self.encoder.train()
        self.classifier.train()
        
        return loss.item(), accuracy
    
    def train_epoch(self, epoch):
        self.encoder.train()
        self.classifier.train()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(
                self.train_loader,
                total=self.steps_per_epoch,
                desc=f"Epoch {epoch+1}/{NUM_EPOCHS}",
                dynamic_ncols=True,
                smoothing=0.1,
                leave=True,
                disable=not sys.stdout.isatty()
            )
                    
        for batch in pbar:
            if num_batches >= self.steps_per_epoch:
                break
            if len(batch) == 4:
                signals, rr, rr_lengths, labels = batch
            else:
                signals, rr, labels = batch
                rr_lengths = None
            
            signals = signals.to(self.device, non_blocking=True)
            rr = rr.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            
            if rr_lengths is not None:
                rr_lengths = rr_lengths.to(self.device)
            
            self.optimizer.zero_grad()
            
            if rr_lengths is not None:
                logits = self.classifier(signals, rr, rr_lengths)
            else:
                logits = self.classifier(signals, rr)
            
            loss = self.criterion(logits, labels)
            
            loss.backward()
            
            # Clip gradients from both encoder and classifier (important after unfreeze)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.encoder.parameters() if p.requires_grad] +
                [p for p in self.classifier.parameters() if p.requires_grad],
                max_norm=1.0
            )
            
            self.optimizer.step()
            
            # Compute batch accuracy directly from logits
            preds = torch.argmax(logits, dim=1)
            batch_acc = (preds == labels).float().mean().item()
            
            total_loss += loss.item()
            num_batches += 1
                
            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{batch_acc:.4f}", 'lr': f"{current_lr:.2e}"})
        
        # Return average loss
        return total_loss / num_batches if num_batches > 0 else 0
    
    def validate(self):
        self.encoder.eval()
        self.classifier.eval()
        
        total_loss = 0.0
        num_batches = 0
        all_preds = []
        all_labels = []
        
        # pbar = tqdm(self.val_loader, desc="Validation")
        
        with torch.no_grad():
            for batch in self.val_loader:
                if num_batches >= self.val_steps:
                    break

                if len(batch) == 4:
                    signals, rr, rr_lengths, labels = batch
                else:
                    signals, rr, labels = batch
                    rr_lengths = None
                
                signals = signals.to(self.device, non_blocking=True)
                rr = rr.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                if rr_lengths is not None:
                    logits = self.classifier(signals, rr, rr_lengths.to(self.device))
                else:
                    logits = self.classifier(signals, rr)
                
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                num_batches += 1
                
                preds = torch.argmax(logits, dim=1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        accuracy = np.mean(all_preds == all_labels)
        f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)  # type: ignore
        
        # logger.info(f"\nConfusion Matrix:\n{confusion_matrix(all_labels, all_preds)}")
        
        return avg_loss, accuracy, f1_macro
    
    def load_checkpoint(self, ckpt_path):
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint not found: {ckpt_path}")
            return 0
        
        logger.info(f"Loading checkpoint from {ckpt_path}")
        
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        
        self.encoder.load_state_dict(checkpoint["encoder"], strict=True)
        self.classifier.load_state_dict(checkpoint["classifier"], strict=True)
        
        if "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            except:
                logger.warning("Optimizer state mismatch, skipping")
        if "scheduler" in checkpoint:
            try:
                self.scheduler.load_state_dict(checkpoint["scheduler"])
            except:
                logger.warning("Scheduler state mismatch, skipping")
        
        start_epoch = checkpoint.get("epoch", 0) + 1
        self.best_val_f1 = checkpoint.get("val_f1", 0)
        
        logger.info(f"Resumed from epoch {start_epoch}")
        
        return start_epoch
    
    def train(self):
        logger.info("\n" + "="*70)
        logger.info("Starting Phase 2 Fine-Tuning")
        logger.info("="*70 + "\n")
        
        self.setup_loss_and_optimizer(use_class_weights=USE_CLASS_WEIGHTS)
        
        start_epoch = 0
        resume_path = os.path.join(self.save_dir, "last_model_ecg_cfc.pt")
        if os.path.exists(resume_path):
            start_epoch = self.load_checkpoint(resume_path)
        
        # Restore training stage if resuming from Stage 2
        if start_epoch >= WARMUP_EPOCHS:
            for p in self.encoder.parameters():
                p.requires_grad = True
            logger.info("Resumed in Stage 2 (encoder unfrozen)")
        
        epoch_times = []
        epoch_start_time = None
        
        for epoch in range(start_epoch, NUM_EPOCHS):
            epoch_start_time = time.time()
            
            if epoch == WARMUP_EPOCHS:
                self.unfreeze_encoder()
            
            train_loss = self.train_epoch(epoch)
            val_loss, val_acc, val_f1 = self.validate()
            
            epoch_duration = time.time() - epoch_start_time
            epoch_times.append(epoch_duration)
            if len(epoch_times) > 5:
                epoch_times.pop(0)
            
            avg_epoch_time = sum(epoch_times) / len(epoch_times)
            remaining_epochs = NUM_EPOCHS - (epoch + 1)
            eta_seconds = avg_epoch_time * remaining_epochs
            
            eta_str = ""
            if eta_seconds > 0:
                hours = int(eta_seconds // 3600)
                minutes = int((eta_seconds % 3600) // 60)
                if hours > 0:
                    eta_str = f" ETA: {hours}h {minutes}m"
                else:
                    eta_str = f" ETA: {minutes}m"
            
            tqdm.write(
                    f"Epoch {epoch+1}/{NUM_EPOCHS} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Val F1: {val_f1:.4f} | "
                    f"Time: {epoch_duration:.1f}s"
                )
            
            self.scheduler.step()
            
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.patience_counter = 0
                
                ckpt_path = os.path.join(self.save_dir, "best_model_ecg_cfc.pt")
                torch.save({
                    "encoder": self.encoder.state_dict(),
                    "classifier": self.classifier.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_f1": val_f1
                }, ckpt_path)
                logger.info(f"Saved BEST model (F1: {val_f1:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= PATIENCE:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
            
            last_ckpt_path = os.path.join(self.save_dir, "last_model_ecg_cfc.pt")
            torch.save({
                "encoder": self.encoder.state_dict(),
                "classifier": self.classifier.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": epoch
            }, last_ckpt_path)
        
        logger.info(f"\nTraining Complete! Best Val F1: {self.best_val_f1:.4f}")
        final_path = os.path.join(self.save_dir, "best_model_final_ecg_cfc.pt")
        torch.save({
            "encoder": self.encoder.state_dict(),
            "classifier": self.classifier.state_dict(),
            "val_f1": self.best_val_f1
        }, final_path)
        logger.info(f"Saved final best model to {final_path}")

############################################################
# EXECUTION
############################################################
if __name__ == "__main__":
    from models.quartznet_encoder import QuartzNetEncoder
    from models.ecg_classifier import ECGClassifier
    from data.phase2_dataloader import create_phase2_loader
    from losses.focal_loss import FocalLoss
    
    logger.info("[*] Phase 2: Supervised Fine-Tuning Initialization")
    
    encoder = QuartzNetEncoder()
    if os.path.exists(MODEL_CHECKPOINT):
        logger.info(f"[*] Loading pretrained encoder from {MODEL_CHECKPOINT}")
        encoder.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=device))
    else:
        logger.warning("[!] Encoder checkpoint not found! Training from scratch.")
    
    classifier = ECGClassifier(encoder, num_classes=3)
    
    train_loader = create_phase2_loader(WDS_DIR, split='train', batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    val_loader = create_phase2_loader(WDS_DIR, split='val', batch_size=BATCH_SIZE, num_workers= 4)
    
    trainer = Phase2Trainer(encoder, classifier, train_loader, val_loader, device, SAVE_DIR, STEPS_PER_EPOCH, VAL_STEPS)
    trainer.train()

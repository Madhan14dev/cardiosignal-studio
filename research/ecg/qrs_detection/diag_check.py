"""
PRE-TRAINING DIAGNOSTIC
Verify model, loss, and data pipeline to catch issues before training starts.
Run this FIRST.
"""

from pathlib import Path
import os
import sys
import torch
import logging
import glob

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Assuming your project structure
BASE_DIR = str(Path(__file__).resolve().parent)
sys.path.insert(0, BASE_DIR)

from models.barlow_model import BarlowTwinsModel
from losses.barlow_loss import BarlowTwinsLoss
from data.ssl_dataset import build_ssl_dataset
from torch.utils.data import DataLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Device: {DEVICE}")

# =====================================================
# TEST 1: MODEL FORWARD PASS
# =====================================================
logger.info("\n" + "="*70)
logger.info("TEST 1: Model Forward Pass (Random Data)")
logger.info("="*70)

model = BarlowTwinsModel().to(DEVICE)
model.eval()

with torch.no_grad():
    x1_dummy = torch.randn(16, 1, 3750).to(DEVICE)
    x2_dummy = torch.randn(16, 1, 3750).to(DEVICE)
    
    h1, h2 = model(x1_dummy, x2_dummy)
    
    logger.info(f"Input shape: {x1_dummy.shape}")
    logger.info(f"Output (h1) shape: {h1.shape}")
    logger.info(f"Output (h2) shape: {h2.shape}")
    logger.info(f"h1 stats: mean={h1.mean():.6f}, std={h1.std():.6f}, min={h1.min():.6f}, max={h1.max():.6f}")
    logger.info(f"h2 stats: mean={h2.mean():.6f}, std={h2.std():.6f}, min={h2.min():.6f}, max={h2.max():.6f}")
    
    # Check for NaN
    if torch.isnan(h1).any() or torch.isnan(h2).any():
        logger.error("[FAIL] Model outputs contain NaN!")
        sys.exit(1)
    else:
        logger.info("[PASS] Model outputs are valid (no NaN)")

# =====================================================
# TEST 2: LOSS COMPUTATION
# =====================================================
logger.info("\n" + "="*70)
logger.info("TEST 2: Loss Computation")
logger.info("="*70)

criterion = BarlowTwinsLoss(lambda_coeff=1e-2)
criterion.to(DEVICE)

with torch.no_grad():
    loss = criterion(h1, h2)
    
    logger.info(f"Loss: {loss.item():.6f}")
    
    if loss.item() > 100:
        logger.warning(f"[WARNING] Loss is very high ({loss.item():.2f}). This might be expected for first step, but investigate if it stays > 10 after epoch 1.")
    
    if torch.isnan(loss) or torch.isinf(loss):
        logger.error("[FAIL] Loss is NaN or Inf!")
        sys.exit(1)
    else:
        logger.info("[PASS] Loss is valid (no NaN/Inf)")

# =====================================================
# TEST 3: DATA PIPELINE
# =====================================================
logger.info("\n" + "="*70)
logger.info("TEST 3: Data Pipeline (Load Real Data)")
logger.info("="*70)

# Collect shards
TRAIN_DATASETS = ["longterm_af", "mitbih_af", "shdb_af"]
shards = []

for ds in TRAIN_DATASETS:
    pattern = os.path.join(BASE_DIR, f"dataset/ecg_dataset_res_2/{ds}/train-*.tar")
    found = sorted(glob.glob(pattern))
    logger.info(f"{ds}: {len(found)} shards")
    shards.extend(found)

if not shards:
    logger.error("[FAIL] No training shards found!")
    sys.exit(1)

# Build dataset and loader
logger.info(f"Total shards: {len(shards)}")
logger.info("Building dataset...")

dataset = build_ssl_dataset(shards[:2])  # Use only first 2 shards for fast testing

loader = DataLoader(
    dataset,
    batch_size=128,
    num_workers=4,
    pin_memory=True,
)

logger.info("Loading first batch...")
batch_count = 0
for x1_batch, x2_batch in loader:
    batch_count += 1
    
    x1_batch = x1_batch.to(DEVICE)
    x2_batch = x2_batch.to(DEVICE)
    
    logger.info(f"Batch {batch_count}:")
    logger.info(f"  x1 shape: {x1_batch.shape}, dtype: {x1_batch.dtype}")
    logger.info(f"  x2 shape: {x2_batch.shape}, dtype: {x2_batch.dtype}")
    logger.info(f"  x1 stats: mean={x1_batch.mean():.6f}, std={x1_batch.std():.6f}, min={x1_batch.min():.6f}, max={x1_batch.max():.6f}")
    logger.info(f"  x2 stats: mean={x2_batch.mean():.6f}, std={x2_batch.std():.6f}, min={x2_batch.min():.6f}, max={x2_batch.max():.6f}")
    
    # Check for NaN
    if torch.isnan(x1_batch).any() or torch.isnan(x2_batch).any():
        logger.error("[FAIL] Data contains NaN!")
        sys.exit(1)
    
    if batch_count >= 3:
        break

logger.info(f"[PASS] Loaded {batch_count} batches successfully (no NaN)")

# =====================================================
# TEST 4: END-TO-END (Data -> Model -> Loss)
# =====================================================
logger.info("\n" + "="*70)
logger.info("TEST 4: End-to-End (Data -> Model -> Loss)")
logger.info("="*70)

model.train()
criterion.step_count = 0  # Reset debug counter

for x1_batch, x2_batch in loader:
    x1_batch = x1_batch.to(DEVICE)
    x2_batch = x2_batch.to(DEVICE)
    
    with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
        h1, h2 = model(x1_batch, x2_batch)
        loss = criterion(h1, h2)
    
    logger.info(f"Forward pass successful: loss={loss.item():.6f}")
    
    if loss.item() > 10000:
        logger.error("[FAIL] Loss exploded (>10000). Model or data pipeline is broken.")
        sys.exit(1)
    
    break

logger.info("\n" + "="*70)
logger.info("[SUCCESS] All diagnostics passed! Ready to train.")
logger.info("="*70)

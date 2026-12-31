from pathlib import Path
import os
import glob
import torch
import numpy as np
import webdataset as wds
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from tqdm import tqdm
import logging

from models.ecg_encoder import ECGEncoder
from data.ecg_dataset import build_ecg_dataloader, TARGET_LENGTH

# =====================================================
# CONFIG
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = str(Path(__file__).resolve().parent)
MODEL_PATH = os.path.join(BASE_DIR, "ecg_model", "best_ecg_model.pt")
TEST_SHARDS = sorted(glob.glob(os.path.join(BASE_DIR, "dataset", "ecg_dataset_res", "*", "test-*.tar")))

BATCH_SIZE = 256

THRESHOLD = 0.5
TOLERANCE_SAMPLES = int(0.05 * 250)  # ±50 ms @ 250 Hz = ±12.5 ms

SAVE_PLOTS = True
PLOT_DIR = os.path.join(BASE_DIR, "ecg_eval_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# =====================================================
# PEAK EXTRACTION
# =====================================================

def extract_peaks(signal):
    """Find QRS peaks in a binary mask."""
    peaks, _ = find_peaks(signal, distance=30)  # ~120 ms at 250 Hz
    return peaks

# =====================================================
# PEAK MATCHING
# =====================================================

def match_peaks(pred_peaks, gt_peaks):
    """Match predicted peaks to ground truth within tolerance window."""
    matched = 0
    used = set()

    for p in pred_peaks:
        for i, g in enumerate(gt_peaks):
            if i in used:
                continue
            if abs(p - g) <= TOLERANCE_SAMPLES:
                matched += 1
                used.add(i)
                break

    FP = len(pred_peaks) - matched
    FN = len(gt_peaks) - matched

    return matched, FP, FN

# =====================================================
# VISUALIZATION
# =====================================================

def plot_sample(ecg, gt_mask, pred_mask, sample_idx):
    """Plot ECG signal with GT and predicted QRS masks."""
    plt.figure(figsize=(12, 4))

    plt.plot(ecg, label="ECG", alpha=0.7)
    plt.plot(gt_mask * np.max(ecg), label="GT QRS", linewidth=2)
    plt.plot(pred_mask * np.max(ecg), label="Pred QRS", linestyle="--")

    plt.legend()
    plt.title(f"Sample {sample_idx}")
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(os.path.join(PLOT_DIR, f"sample_{sample_idx}.png"), dpi=150)

    plt.close()

# =====================================================
# EVALUATION
# =====================================================

def evaluate():
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Found {len(TEST_SHARDS)} test shards")

    if not TEST_SHARDS:
        raise FileNotFoundError(f"No test shards found at: {os.path.join(BASE_DIR, 'dataset/ecg_dataset_res/*/test-*.tar')}")

    # --- Load model ---
    logger.info("Loading model...")
    model = ECGEncoder().to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # --- Build dataloader (reuses existing implementation) ---
    logger.info("Building test dataloader...")
    loader = build_ecg_dataloader(TEST_SHARDS, BATCH_SIZE, shuffle=False, num_workers=4)

    # Count total samples for tqdm progress bar
    logger.info("Counting total samples for progress bar...")
    total_samples = 0
    for shard in TEST_SHARDS:
        ds = wds.WebDataset(shard)
        for _ in ds:
            total_samples += 1
    total_batches = (total_samples + BATCH_SIZE - 1) // BATCH_SIZE
    logger.info(f"Total samples: {total_samples}, expected batches: {total_batches}")

    total_TP = 0
    total_FP = 0
    total_FN = 0
    sample_count = 0

    logger.info("Running evaluation...")

    with torch.no_grad():
        for batch_idx, (ecg, mask) in enumerate(tqdm(loader, desc="Evaluating", unit="batch", total=total_batches)):

            ecg = ecg.to(DEVICE)
            mask = mask.cpu().numpy()

            logits, _ = model(ecg)
            probs = torch.sigmoid(logits).cpu().numpy()

            for i in range(ecg.size(0)):
                pred_mask = (probs[i] > THRESHOLD).astype(int)
                gt_mask = mask[i]

                pred_peaks = extract_peaks(pred_mask)
                gt_peaks = extract_peaks(gt_mask)

                TP, FP, FN = match_peaks(pred_peaks, gt_peaks)

                total_TP += TP
                total_FP += FP
                total_FN += FN
                sample_count += 1

                if sample_count <= 5:  # visualize first 5 samples
                    plot_sample(
                        ecg[i].cpu().numpy().squeeze(),
                        gt_mask,
                        pred_mask,
                        sample_count - 1
                    )

    # --- Compute metrics ---
    precision = total_TP / (total_TP + total_FP + 1e-6)
    recall = total_TP / (total_TP + total_FN + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    logger.info("========== PEAK EVALUATION ==========")
    logger.info(f"Samples evaluated: {sample_count}")
    logger.info(f"Precision : {precision:.4f}")
    logger.info(f"Recall    : {recall:.4f}")
    logger.info(f"F1 Score  : {f1:.4f}")
    logger.info(f"TP: {total_TP} | FP: {total_FP} | FN: {total_FN}")
    logger.info("=====================================")

    return precision, recall, f1

# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":
    evaluate()

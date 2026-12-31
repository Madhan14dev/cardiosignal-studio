# =====================================================
# TEST EVALUATION SCRIPT (SEGMENTATION)
# =====================================================
# Features:
# - Loads best trained model
# - Runs on TEST split
# - Computes IoU, QRS_F1, Boundary Error
# - tqdm progress bar
# - Robust checkpoint loading
# - Production-safe logging
# =====================================================

import os
import json
import torch
import logging
from tqdm import tqdm

from utils.config import CFG
from data.seg_dataset import build_loader
from models.seg_model import ECGSegmentationModel
from utils.metrics import SegmentationMetrics


# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("TEST_EVAL")

#=====================================================
# PATHS
# =====================================================

best_model_path = os.path.join(CFG.base_dir, "ecg_model/best_segmentation_model_2_2.pt")
test_steps = CFG.test_samples // CFG.batch_size
# =====================================================
# LOAD MODEL
# =====================================================

def load_model(model, path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

    checkpoint = torch.load(path, map_location=device)

    # support both raw state_dict or checkpoint dict
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=False)

    logger.info(f"✓ Loaded model from {path}")
    return model


# =====================================================
# TEST EVALUATION
# =====================================================

def evaluate():

    device = torch.device(CFG.device if torch.cuda.is_available() else "cpu")

    logger.info("Building test loader...")
    test_loader = build_loader("test")

    logger.info("Initializing model...")
    model = ECGSegmentationModel(
        num_classes=CFG.num_classes,
        freeze_encoder=False
    ).to(device)

    model = load_model(model, best_model_path, device)

    model.eval()

    metrics = SegmentationMetrics(
        num_classes=CFG.num_classes,
        qrs_class=CFG.qrs_class
    )

    logger.info("Starting evaluation...")

    pbar = tqdm(
        test_loader,
        total=test_steps,
        desc="Test Evaluation",
        dynamic_ncols=True
    )

    with torch.no_grad():
        for step, (ecg, mask) in enumerate(pbar):

            ecg = ecg.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            logits = model(ecg)
            pred = torch.argmax(logits, dim=1)

            metrics.update(pred, mask)

            if step % 20 == 0:
                pbar.set_postfix({"processed": step})

    # =====================================================
    # FINAL METRICS
    # =====================================================

    results = metrics.compute()

    mean_iou = results["mean_iou"]
    qrs_f1 = results["qrs_f1"]
    boundary_error = results["boundary_error"]

    logger.info("===== TEST RESULTS =====")
    logger.info(f"Mean IoU       : {mean_iou:.4f}")
    logger.info(f"QRS F1 Score   : {qrs_f1:.4f}")
    logger.info(f"Boundary Error : {boundary_error:.4f}")

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    output_path = "test_results_2.json"
    def sanitize(obj):
        if isinstance(obj, torch.Tensor):
            if obj.numel() == 1:
                return obj.item()
            else:
                return obj.tolist()
        elif isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [sanitize(v) for v in obj]
        else:
            return obj

    with open(output_path, "w") as f:
        json.dump(sanitize(results), f, indent=2)

    logger.info(f"✓ Results saved to {output_path}")


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":
    evaluate()
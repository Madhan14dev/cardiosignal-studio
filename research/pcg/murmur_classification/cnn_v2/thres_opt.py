from pathlib import Path
import os
import json
import torch
import numpy as np
import logging
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)
from torch.utils.data import DataLoader

from data.dataset_copy import PCGDataset
from models.finetune_model import PCGClassifier
from models.cnn_encoder_copy import PCGEncoder

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =====================================================
# CONFIG
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = str(Path(__file__).resolve().parent)
META_PATH = os.path.join(BASE_DIR, "dataset", "meta_map_nn.json")
MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "best_finetuned_model_cnn_1.pt")

BATCH_SIZE = 32

# =====================================================
# DATA
# =====================================================

test_ds = PCGDataset(META_PATH, "test")
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# =====================================================
# MODEL
# =====================================================

encoder = PCGEncoder()
model = PCGClassifier(encoder)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# =====================================================
# COLLECT PREDICTIONS
# =====================================================

probs = []
targets = []

with torch.no_grad():
    for x, y in tqdm(test_loader):
        x = x.to(DEVICE)

        out = model(x)
        p = torch.softmax(out, dim=1)[:, 1].cpu().numpy()

        probs.extend(p)
        targets.extend(y.numpy())

probs = np.array(probs)
targets = np.array(targets)

# =====================================================
# ROC CURVE
# =====================================================

fpr, tpr, thresholds = roc_curve(targets, probs)
auc = roc_auc_score(targets, probs)

logger.info(f"AUROC: {auc:.4f}")

# =====================================================
# THRESHOLD EVALUATION
# =====================================================

def evaluate_threshold(th):
    preds = (probs >= th).astype(int)

    f1 = f1_score(targets, preds)
    sens = recall_score(targets, preds)
    prec = precision_score(targets, preds)

    tn, fp, fn, tp = confusion_matrix(targets, preds).ravel()
    spec = tn / (tn + fp + 1e-6)

    return {
        "threshold": float(th),
        "F1": float(f1),
        "Sensitivity": float(sens),
        "Specificity": float(spec),
        "Precision": float(prec),
        "FP": int(fp),
        "FN": int(fn)
    }

# =====================================================
# SEARCH BEST THRESHOLDS
# =====================================================

results = []

for th in thresholds:
    results.append(evaluate_threshold(th))

f1_scores = np.array([r["F1"] for r in results])
sens_scores = np.array([r["Sensitivity"] for r in results])
spec_scores = np.array([r["Specificity"] for r in results])

# Best F1
best_f1 = results[np.argmax(f1_scores)]

# Best Youden Index
youden = sens_scores + spec_scores - 1
best_youden = results[np.argmax(youden)]

# Best Sensitivity >= 0.90
mask = sens_scores >= 0.90
best_sens = None
if np.any(mask):
    best_sens = results[np.argmax(f1_scores * mask)]

# =====================================================
# OUTPUT
# =====================================================

logger.info("\n========== BEST THRESHOLDS ==========")

logger.info("\nBest F1 Threshold:")
logger.info(best_f1)

logger.info("\nBest Youden Threshold:")
logger.info(best_youden)

if best_sens:
    logger.info("\nBest Threshold (Sensitivity >= 0.90):")
    logger.info(best_sens)
else:
    logger.info("\nNo threshold meets Sensitivity >= 0.90")

# =====================================================
# SAVE RESULTS
# =====================================================

output = {
    "AUROC": float(auc),
    "best_f1": best_f1,
    "best_youden": best_youden,
    "best_sensitivity_constrained": best_sens,
    "all_thresholds": results
}

with open("threshold_analysis_cnn_1.json", "w") as f:
    json.dump(output, f, indent=4)

logger.info("Saved results to threshold_analysis_cnn_1.json")

from pathlib import Path
import os
import json
import torch
import numpy as np
import logging
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    classification_report
)
from torch.utils.data import DataLoader

from data.dataset_copy import PCGDataset
from models.finetune_model import PCGClassifier
from models.cnn_encoder_copy import PCGEncoder

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# =====================================================
# CONFIG
# =====================================================

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE = "cpu"  # for testing, we can use CPU. Change to "cuda" if GPU is available.
BASE_DIR = str(Path(__file__).resolve().parent)
META_PATH = os.path.join(BASE_DIR, "dataset", "meta_map_nn.json")
MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "best_finetuned_model_cnn_1.pt")

BATCH_SIZE = 32
THRESHOLD = 0.45  # can be tuned later

# =====================================================
# DATA
# =====================================================

test_ds = PCGDataset(META_PATH, "test")

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

logger.info(f"Test samples: {len(test_ds)}")

# =====================================================
# MODEL
# =====================================================
encoder = PCGEncoder()
model = PCGClassifier(encoder)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# =====================================================
# EVALUATION
# =====================================================

all_probs = []
all_preds = []
all_targets = []

with torch.no_grad():
    for x, y in tqdm(test_loader):
        x = x.to(DEVICE)

        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()

        preds = (probs >= THRESHOLD).astype(int)

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_targets.extend(y.numpy())

# =====================================================
# METRICS
# =====================================================

all_probs = np.array(all_probs)
all_preds = np.array(all_preds)
all_targets = np.array(all_targets)

auc = roc_auc_score(all_targets, all_probs)
f1 = f1_score(all_targets, all_preds)
sensitivity = recall_score(all_targets, all_preds)
precision = precision_score(all_targets, all_preds)
balanced_acc = balanced_accuracy_score(all_targets, all_preds)

tn, fp, fn, tp = confusion_matrix(all_targets, all_preds).ravel()
specificity = tn / (tn + fp + 1e-6)

# =====================================================
# OUTPUT
# =====================================================

logger.info("========== TEST RESULTS ==========")
logger.info(f"AUROC : {auc:.4f}")
logger.info(f"F1 Score : {f1:.4f}")
logger.info(f"Sensitivity : {sensitivity:.4f}")
logger.info(f"Specificity : {specificity:.4f}")
logger.info(f"Precision : {precision:.4f}")
logger.info(f"Balanced Accuracy : {balanced_acc:.4f}")
logger.info("========== CONFUSION MATRIX ==========")
logger.info(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

logger.info("========== CLASSIFICATION REPORT ==========")
logger.info("\n" + classification_report(all_targets, all_preds))

# =====================================================
# SAVE RESULTS 
# =====================================================

results = {
    "AUROC": float(auc),
    "F1": float(f1),
    "Sensitivity": float(sensitivity),
    "Specificity": float(specificity),
    "Precision": float(precision),
    "BalancedAccuracy": float(balanced_acc),
    "ConfusionMatrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }
}

with open("test_results_cnn_1.json", "w") as f:
    json.dump(results, f, indent=4)

logger.info("Results saved to test_results_cnn_1.json")

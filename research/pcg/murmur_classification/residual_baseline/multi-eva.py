import os
import json
import torch
import numpy as np
import logging
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from data.dataset import compute_logmel, reflect_pad, random_crop
from models.finetune_model import PCGClassifier
import librosa

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =====================================================
# CONFIG
# =====================================================
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE = "cpu"  # for testing, we can use CPU. Change to "cuda" if GPU is available.
BASE_DIR = "/home/hariramanan/Project/madhan/hs_res_model"
META_PATH = os.path.join(BASE_DIR, "dataset", "meta_map_fn.json")
MODEL_PATH = os.path.join(BASE_DIR, "hs_model", "best_finetuned_model_v2.pt")

SAMPLE_RATE = 2000
TARGET_LEN = SAMPLE_RATE * 15

N_CROPS = 5
THRESHOLD = 0.518  # optimized threshold

# =====================================================
# LOAD META
# =====================================================

with open(META_PATH, "r") as f:
    meta = json.load(f)

test_items = [v for v in meta.values() if v["split"] == "test"]

logger.info(f"Test samples: {len(test_items)}")

# =====================================================
# MODEL
# =====================================================

model = PCGClassifier()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# =====================================================
# MULTI-CROP INFERENCE
# =====================================================

def get_multi_crop_prediction(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE)
    y = (y - np.mean(y)) / (np.std(y) + 1e-6)

    crop_probs = []

    for _ in range(N_CROPS):
        crop = random_crop(y)
        mel = compute_logmel(crop)

        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(mel)
            prob = torch.softmax(out, dim=1)[:, 1].item()

        crop_probs.append(prob)

    return np.mean(crop_probs)

# =====================================================
# EVALUATION
# =====================================================

all_probs = []
all_preds = []
all_targets = []

for item in tqdm(test_items):
    path = item["path"]
    label = item["label"]

    prob = get_multi_crop_prediction(path)
    pred = int(prob >= THRESHOLD)

    all_probs.append(prob)
    all_preds.append(pred)
    all_targets.append(label)

all_probs = np.array(all_probs)
all_preds = np.array(all_preds)
all_targets = np.array(all_targets)

# =====================================================
# METRICS
# =====================================================

auc = roc_auc_score(all_targets, all_probs)
f1 = f1_score(all_targets, all_preds)
sens = recall_score(all_targets, all_preds)
prec = precision_score(all_targets, all_preds)

tn, fp, fn, tp = confusion_matrix(all_targets, all_preds).ravel()
spec = tn / (tn + fp + 1e-6)

# =====================================================
# OUTPUT
# =====================================================

logger.info("\n========== MULTI-CROP TEST RESULTS ==========")
logger.info(f"AUROC       : {auc:.4f}")
logger.info(f"F1 Score    : {f1:.4f}")
logger.info(f"Sensitivity : {sens:.4f}")
logger.info(f"Specificity : {spec:.4f}")
logger.info(f"Precision   : {prec:.4f}")

logger.info("\n========== CONFUSION MATRIX ==========")
logger.info(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

# =====================================================
# SAVE RESULTS
# =====================================================

results = {
    "AUROC": float(auc),
    "F1": float(f1),
    "Sensitivity": float(sens),
    "Specificity": float(spec),
    "Precision": float(prec),
    "ConfusionMatrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    },
    "N_CROPS": N_CROPS,
    "Threshold": THRESHOLD
}

with open("multi_crop_results.json", "w") as f:
    json.dump(results, f, indent=4)

logger.info("\nResults saved to multi_crop_results.json")
from pathlib import Path
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.transformer")
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    recall_score,
    precision_score
)

from config import *
from data.dataset_builder import MurmurDataset
from data.dataset_loader import get_dataset_by_split
from models.murmur_model_small import MurmurModel


# ---------------------------------------------------
# PATHS
# ---------------------------------------------------

WHISPER_BASELINE_DIR = Path(__file__).resolve().parents[1] / "whisper_baselines/supervised"

MODEL_PATH = str(WHISPER_BASELINE_DIR / "hs_model/best_hs_murmur_ws_sw_bilstm_tp_gate_model.pt")
REPORT_PATH = str(WHISPER_BASELINE_DIR / "hs_model/evaluation_report_old_best_model.txt")


# ---------------------------------------------------
# LOAD TEST SPLIT
# ---------------------------------------------------

test_meta = get_dataset_by_split("test", SPLIT_JSON)
print(f"Test files: {len(test_meta)}")


# ---------------------------------------------------
# DATASET
# ---------------------------------------------------

test_ds = MurmurDataset(
    AUDIO_DIR,
    test_meta,
    sr=SAMPLE_RATE,
    window_sec=window_sec,
)

test_dl = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)


# ---------------------------------------------------
# EVALUATION FUNCTION
# ---------------------------------------------------

def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for wav, y in loader:
            wav = wav.to(device)

            logits = model(wav)
            prob = torch.softmax(logits, dim=1)[:, 1]

            y_true.extend(y.numpy())
            y_prob.extend(prob.detach().cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    y_pred = (y_prob > 0.45).astype(int)

    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Calculate metrics
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

    return {
        "balanced_accuracy": balanced_acc,
        "roc_auc": roc_auc,
        "f1_score": f1,
        "recall": recall,
        "specificity": specificity,
        "sensitivity": sensitivity,
        "confusion_matrix": cm,
        "classification_report": classification_report(y_true, y_pred, digits=4)
    }


# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

print("Evaluating FP32 model...")

model = MurmurModel().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))


# ---------------------------------------------------
# RUN EVALUATION
# ---------------------------------------------------

results = evaluate_model(model, test_dl, DEVICE)


# ---------------------------------------------------
# SAVE REPORT
# ---------------------------------------------------

with open(REPORT_PATH, "w") as f:

    f.write("====================================================\n")
    f.write(" Heart Sound Murmur Classification Evaluation Report\n")
    f.write("====================================================\n")
    f.write(f"Generated on: {datetime.now()}\n\n")

    f.write("----------------------------------------------------\n")
    f.write("FP32 MODEL RESULTS\n")
    f.write("----------------------------------------------------\n")
    f.write(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}\n")
    f.write(f"ROC-AUC: {results['roc_auc']:.4f}\n")
    f.write(f"F1 Score: {results['f1_score']:.4f}\n")
    f.write(f"Recall: {results['recall']:.4f}\n")
    f.write(f"Specificity: {results['specificity']:.4f}\n")
    f.write(f"Sensitivity: {results['sensitivity']:.4f}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(results["confusion_matrix"], separator=','))
    f.write("\n\n")
    f.write(results["classification_report"])


print(f"\nEvaluation report saved at:\n{REPORT_PATH}")

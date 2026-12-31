import os
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score
)

from config import *
from hs_model_dir.data.dataset_builder import MurmurDataset
from data.dataset_builder import get_dataset_by_split
from qmodel.murmur_model import MurmurModel


# ---------------------------------------------------
# PATHS
# ---------------------------------------------------

SPLIT_JSON = "/home/hariramanan/Project/madhan/HS_DS/HS_DS/dataset_split_v1.1.json"

FP32_MODEL_PATH = "/home/hariramanan/Project/madhan/hs_model/hs_murmur_quartz_bilstm_tp_gate_model.pt"
FP16_MODEL_PATH = "/home/hariramanan/Project/madhan/hs_model/hs_murmur_fp16_quartz.pt"

REPORT_PATH = "/home/hariramanan/Project/madhan/hs_model/evaluation_report_final.txt"


# ---------------------------------------------------
# LOAD TEST SPLIT (NO MORE train_test_split ❌)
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
    stride_sec=stride_sec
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

def evaluate_model(model, loader, device, use_fp16=False):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for wav, y in loader:
            wav = wav.to(device)

            if use_fp16:
                wav = wav.half()

            logits = model(wav)
            prob = torch.softmax(logits, dim=1)[:, 1]

            y_true.extend(y.numpy())
            y_prob.extend(prob.detach().cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    y_pred = (y_prob > 0.5).astype(int)

    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "f1_score": f1_score(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, digits=4)
    }


# ---------------------------------------------------
# LOAD FP32 MODEL
# ---------------------------------------------------

print("Evaluating FP32 model...")

fp32_model = MurmurModel().to(DEVICE)
fp32_model.load_state_dict(torch.load(FP32_MODEL_PATH, map_location=DEVICE))

fp32_results = evaluate_model(fp32_model, test_dl, DEVICE, use_fp16=False)


# ---------------------------------------------------
# LOAD FP16 MODEL
# ---------------------------------------------------

print("Evaluating FP16 model...")

fp16_model = MurmurModel().to(DEVICE)
fp16_model.load_state_dict(torch.load(FP16_MODEL_PATH, map_location=DEVICE))

fp16_model.eval()
fp16_model.half()

# ⚠️ Keep mel layer in FP32 (important)
if hasattr(fp16_model, "mel"):
    fp16_model.mel.float()

fp16_results = evaluate_model(fp16_model, test_dl, DEVICE, use_fp16=True)


# ---------------------------------------------------
# GENERATE REPORT
# ---------------------------------------------------

with open(REPORT_PATH, "w") as f:

    f.write("====================================================\n")
    f.write(" Heart Sound Murmur Classification Evaluation Report\n")
    f.write("====================================================\n")
    f.write(f"Generated on: {datetime.now()}\n\n")

    # FP32
    f.write("----------------------------------------------------\n")
    f.write("FP32 MODEL RESULTS\n")
    f.write("----------------------------------------------------\n")
    f.write(f"Balanced Accuracy: {fp32_results['balanced_accuracy']:.4f}\n")
    f.write(f"ROC-AUC: {fp32_results['roc_auc']:.4f}\n")
    f.write(f"F1 Score: {fp32_results['f1_score']:.4f}\n\n")
    f.write(fp32_results["classification_report"])
    f.write("\n\n")

    # FP16
    f.write("----------------------------------------------------\n")
    f.write("FP16 MODEL RESULTS\n")
    f.write("----------------------------------------------------\n")
    f.write(f"Balanced Accuracy: {fp16_results['balanced_accuracy']:.4f}\n")
    f.write(f"ROC-AUC: {fp16_results['roc_auc']:.4f}\n")
    f.write(f"F1 Score: {fp16_results['f1_score']:.4f}\n\n")
    f.write(fp16_results["classification_report"])
    f.write("\n\n")

    # Difference
    f.write("----------------------------------------------------\n")
    f.write("PERFORMANCE DIFFERENCE (FP32 - FP16)\n")
    f.write("----------------------------------------------------\n")
    f.write(f"Balanced Accuracy Drop: "
            f"{fp32_results['balanced_accuracy'] - fp16_results['balanced_accuracy']:.4f}\n")
    f.write(f"ROC-AUC Drop: "
            f"{fp32_results['roc_auc'] - fp16_results['roc_auc']:.4f}\n")
    f.write(f"F1 Score Drop: "
            f"{fp32_results['f1_score'] - fp16_results['f1_score']:.4f}\n")


print(f"\nEvaluation report saved at:\n{REPORT_PATH}")
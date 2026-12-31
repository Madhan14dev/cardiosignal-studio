from pathlib import Path
import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Import your new modules
from models.quartznet_encoder import QuartzNetEncoder
from models.ecg_classifier import ECGClassifier
from data.phase2_dataloader import create_phase2_loader

#############################################
# CONFIG
#############################################
base_dir = str(Path(__file__).resolve().parent)
device = "cuda" if torch.cuda.is_available() else "cpu"

WDS_DIR = os.path.join(base_dir, "datasets/ecg_dataset_v1")
# Point this to the best model saved by your new trainer
MODEL_PATH = os.path.join(base_dir, "checkpoints", "phase2", "best_model.pt") 

BATCH_SIZE = 256
CLASS_NAMES = ["Normal", "AFIB", "Other"]

#############################################
# LOAD DATASET (WebDataset Format)
#############################################
print(f"\n[*] Loading test dataset from {WDS_DIR}...")

# Uses split='test' to automatically find 'test-*.tar' files
test_loader = create_phase2_loader(
    WDS_DIR, 
    split="test", 
    batch_size=BATCH_SIZE, 
    num_workers=4
)

#############################################
# LOAD MODEL
#############################################
print("\n[*] Loading trained model architecture and weights...")

# 1. Initialize architecture
encoder = QuartzNetEncoder()
classifier = ECGClassifier(encoder, num_classes=3)

# 2. Load the dictionary checkpoint saved by Phase2Trainer
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Checkpoint not found at {MODEL_PATH}")

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

# 3. Apply weights to encoder and classifier separately 
classifier.encoder.load_state_dict(checkpoint["encoder"])
classifier.load_state_dict(checkpoint["classifier"])

classifier = classifier.to(device)
classifier.eval()

#############################################
# INFERENCE LOOP
#############################################
all_preds = []
all_targets = []

print(f"\n[*] Running model inference on {device}...")

with torch.no_grad():
    # WebDataset will naturally exhaust the test shards if resampled=False
    for batch in tqdm(test_loader, desc="Evaluating", dynamic_ncols=True):
        
        # Unpack based on whether rr_lengths is yielded by your dataloader
        if len(batch) == 4:
            signals, rrs, rr_lengths, labels = batch
        else:
            signals, rrs, labels = batch
            rr_lengths = None

        signals = signals.to(device, non_blocking=True)
        rrs = rrs.to(device, non_blocking=True)

        # Forward pass handling variable lengths
        if rr_lengths is not None:
            logits = classifier(signals, rrs, rr_lengths.to(device))
        else:
            logits = classifier(signals, rrs)

        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())

#############################################
# METRICS
#############################################
accuracy = accuracy_score(all_targets, all_preds)

precision = precision_score(
    all_targets, all_preds, average="macro", zero_division=0
)

recall = recall_score(
    all_targets, all_preds, average="macro", zero_division=0
)

f1 = f1_score(
    all_targets, all_preds, average="macro", zero_division=0
)

conf_matrix = confusion_matrix(all_targets, all_preds)

report = classification_report(
    all_targets, all_preds, target_names=CLASS_NAMES, zero_division=0
)

#############################################
# GENERATIVE REPORT
#############################################
summary = f"""
===================================================
      ECG MULTIMODAL MODEL EVALUATION REPORT       
===================================================

## Dataset
Total Test Samples : {len(all_targets)}

## Overall Metrics
Accuracy  : {accuracy:.4f}
Precision : {precision:.4f}
Recall    : {recall:.4f}
Macro F1  : {f1:.4f}

## Confusion Matrix
{conf_matrix}

## Detailed Classification Report
{report}
===================================================
"""

#############################################
# PRINT & SAVE REPORT
#############################################
print(summary)

report_path = os.path.join(base_dir, "evaluation_report.txt")
with open(report_path, "w") as f:
    f.write(summary)

print(f"[*] Report saved to {report_path}")

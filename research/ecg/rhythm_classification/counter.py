from pathlib import Path
from collections import Counter
import os
import torch
from tqdm import tqdm
from data.phase2_dataloader import create_phase2_loader

#############################################
# CONFIG
#############################################
base_dir = str(Path(__file__).resolve().parent)
device = "cuda" if torch.cuda.is_available() else "cpu"

WDS_DIR = os.path.join(base_dir, "datasets/ecg_dataset_v1")

BATCH_SIZE = 256

#############################################
# HELPER FUNCTION
#############################################
def compute_label_distribution(loader, name="Dataset", max_batches=None):
    """
    Computes label distribution safely.
    
    Args:
        loader: DataLoader
        name: Name for logging
        max_batches: If None → full dataset, else partial scan
    """
    counter = Counter()

    for i, batch in enumerate(tqdm(loader, desc=f"Scanning {name}", dynamic_ncols=True)):
        if len(batch) == 4:
            _, _, _, labels = batch
        else:
            _, _, labels = batch

        counter.update(labels.numpy())

        if max_batches is not None and i >= max_batches:
            break

    print(f"\n{name} label distribution:")
    print(counter)

    print(f"{name} unique labels:", sorted(counter.keys()))

    return counter

#############################################
# LOAD DATASETS
#############################################
print(f"\n[*] Loading dataset from {WDS_DIR}...")

test_loader = create_phase2_loader(
    WDS_DIR,
    split="test",
    batch_size=BATCH_SIZE,
    num_workers=4
)

train_loader = create_phase2_loader(
    WDS_DIR,
    split="train",
    batch_size=BATCH_SIZE,
    num_workers=8
)

#############################################
# COMPUTE DISTRIBUTIONS
#############################################

# 🔥 FULL PASS FOR TEST (always safe)
test_counter = compute_label_distribution(
    test_loader,
    name="Test",
    max_batches=None
)

# 🔥 TRAIN: full pass OR partial (choose based on dataset size)

# Option A (RECOMMENDED ONCE): full scan
train_counter = compute_label_distribution(
    train_loader,
    name="Train",
    max_batches=None
)

# Option B (if dataset is huge, uncomment below instead)
# train_counter = compute_label_distribution(
#     train_loader,
#     name="Train (Sampled)",
#     max_batches=2000
# )

#############################################
# SANITY CHECKS
#############################################

print("\n================ SANITY CHECK ================")

train_labels = set(train_counter.keys())
test_labels = set(test_counter.keys())

print("Train Labels:", train_labels)
print("Test Labels :", test_labels)

# 🚨 CRITICAL CHECK
expected_labels = {0, 1, 2}

if train_labels != expected_labels:
    print("\n[WARNING] Train dataset missing classes!")
    print("Expected:", expected_labels, "Got:", train_labels)

if test_labels != expected_labels:
    print("\n[WARNING] Test dataset missing classes!")
    print("Expected:", expected_labels, "Got:", test_labels)

print("\n=============================================")

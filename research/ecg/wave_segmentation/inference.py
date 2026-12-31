#!/usr/bin/env python3
"""
============================================================
ECG SEGMENTATION INFERENCE PIPELINE
============================================================

Pipeline:
1. Load trained segmentation model
2. Stream single sample from WebDataset TAR
3. Run segmentation inference
4. Visualize:
    - ECG waveform
    - QRS annotation
    - Predicted segmentation regions

Author: Production ECG Segmentation System
============================================================
"""

from pathlib import Path
import io
import os
import json
import logging
from typing import Dict

import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import webdataset as wds

from models.seg_model import ECGSegmentationModel


# ============================================================
# CONFIG
# ============================================================

EXPERIMENT_DIR = Path(__file__).resolve().parent

MODEL_CHECKPOINT = str(EXPERIMENT_DIR / "ecg_model/best_segmentation_model_2_2.pt")

DATASET_TAR = str(EXPERIMENT_DIR / "dataset/ecg_segmentation_dataset_final/test-000001.tar")

# ============================================================
# OUTPUT CONFIG
# ============================================================

OUTPUT_DIR = str(EXPERIMENT_DIR / "inference_outputs")

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {
    0: "Background",
    1: "P-wave",
    2: "QRS",
    3: "T-wave"
}

CLASS_COLORS = {
    0: "lightgray",
    1: "royalblue",
    2: "red",
    3: "green"
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

LOGGER = logging.getLogger("ECG_INFERENCE")


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path: str):

    LOGGER.info(f"Loading model: {checkpoint_path}")

    model = ECGSegmentationModel(
        num_classes=4,
        freeze_encoder=False
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    LOGGER.info("Model loaded successfully")

    return model


# ============================================================
# LOAD SINGLE SAMPLE
# ============================================================

def load_single_sample(tar_path: str) -> Dict:

    LOGGER.info(f"Streaming sample from: {tar_path}")

    dataset = (
        wds.WebDataset(
            tar_path,
            shardshuffle=False
        )
    )

    sample = next(iter(dataset))

    LOGGER.info(f"Available sample keys: {list(sample.keys())}")

    # --------------------------------------------------------
    # ECG
    # --------------------------------------------------------

    ecg = np.load(
        io.BytesIO(sample["ecg.npy"])
    ).astype(np.float32)

    # --------------------------------------------------------
    # QRS
    # --------------------------------------------------------

    if "qrs_mask.npy" in sample:

        qrs = np.load(
            io.BytesIO(sample["qrs_mask.npy"])
        ).astype(np.float32)

    else:

        LOGGER.warning("qrs_mask.npy not found")

        qrs = np.zeros_like(ecg)

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata = {}

    if "metadata.json" in sample:

        metadata = json.loads(
            sample["metadata.json"]
        )

    elif "metadata.txt" in sample:

        metadata = {
            "text": sample["metadata.txt"].decode("utf-8")
        }

    LOGGER.info(f"ECG shape : {ecg.shape}")
    LOGGER.info(f"QRS shape : {qrs.shape}")

    return {
        "ecg": ecg,
        "qrs": qrs,
        "metadata": metadata
    }


# ============================================================
# PREPROCESS
# ============================================================

def preprocess(ecg: np.ndarray):

    ecg = ecg.astype(np.float32)

    # -----------------------------------
    # Z-score normalization
    # -----------------------------------

    ecg = (
        ecg - ecg.mean()
    ) / (
        ecg.std() + 1e-8
    )

    tensor = (
        torch.from_numpy(ecg)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    return tensor.to(DEVICE)


# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def run_inference(model, ecg_tensor):

    logits = model(ecg_tensor)

    probs = torch.softmax(logits, dim=1)

    pred_mask = torch.argmax(
        probs,
        dim=1
    )

    pred_mask = pred_mask.squeeze(0).cpu().numpy()

    return pred_mask
    
def parse_metadata_text(text):

    metadata = {}

    for line in text.splitlines():

        if "=" in line:

            k, v = line.split("=", 1)

            metadata[k.strip()] = v.strip()

    return metadata

# ============================================================
# VISUALIZATION
# ============================================================

def overlay_segments(ax, ecg, pred_mask):

    time_axis = np.arange(len(ecg))

    ax.plot(
        time_axis,
        ecg,
        color="black",
        linewidth=1
    )

    for cls_id, cls_name in CLASS_NAMES.items():

        if cls_id == 0:
            continue

        mask = pred_mask == cls_id

        ax.fill_between(
            time_axis,
            ecg.min(),
            ecg.max(),
            where=mask,
            alpha=0.25,
            color=CLASS_COLORS[cls_id],
            label=cls_name
        )

    ax.set_title("Predicted ECG Segmentation")
    ax.grid(True)
    ax.legend()


def plot_results(
    ecg,
    qrs,
    pred_mask,
    metadata,
    save_path
):

    time_axis = np.arange(len(ecg))

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(18, 11),
        sharex=True
    )

    # ========================================================
    # ORIGINAL ECG
    # ========================================================

    axes[0].plot(
        time_axis,
        ecg,
        linewidth=1
    )

    axes[0].set_title("Original ECG")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)

    # ========================================================
    # QRS
    # ========================================================

    axes[1].plot(
        time_axis,
        ecg,
        linewidth=1
    )

    qrs_positions = np.where(qrs > 0)[0]

    axes[1].vlines(
        qrs_positions,
        ymin=ecg.min(),
        ymax=ecg.max(),
        color="red",
        alpha=0.35
    )

    axes[1].set_title("QRS Annotation")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)

    # ========================================================
    # SEGMENTATION
    # ========================================================

    axes[2].plot(
        time_axis,
        ecg,
        color="black",
        linewidth=1
    )

    for cls_id, cls_name in CLASS_NAMES.items():

        if cls_id == 0:
            continue

        mask = pred_mask == cls_id

        axes[2].fill_between(
            time_axis,
            ecg.min(),
            ecg.max(),
            where=mask,
            alpha=0.25,
            color=CLASS_COLORS[cls_id],
            label=cls_name
        )

    axes[2].set_title("Predicted ECG Segmentation")
    axes[2].set_xlabel("Time")
    axes[2].set_ylabel("Amplitude")
    axes[2].legend()
    axes[2].grid(True)

    # ========================================================
    # METADATA
    # ========================================================

    if metadata:

        fig.suptitle(
            str(metadata),
            fontsize=9
        )

    plt.tight_layout()

    # ========================================================
    # SAVE
    # ========================================================

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    LOGGER.info(f"Saved visualization: {save_path}")

    plt.close(fig)

# ============================================================
# MAIN
# ============================================================

def main():

    LOGGER.info("Starting ECG segmentation inference")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = load_model(
        MODEL_CHECKPOINT
    )

    # --------------------------------------------------------
    # SAMPLE
    # --------------------------------------------------------

    sample = load_single_sample(
        DATASET_TAR
    )

    ecg = sample["ecg"]
    qrs = sample["qrs"]
    metadata = sample["metadata"]

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    ecg_tensor = preprocess(ecg)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    pred_mask = run_inference(
        model,
        ecg_tensor
    )

    LOGGER.info("Inference completed")

    # --------------------------------------------------------
    # VISUALIZATION
    # --------------------------------------------------------

    sample_name = metadata.get(
    "record_id",
    "ecg_sample"
    )

    save_path = os.path.join(
        OUTPUT_DIR,
        f"{sample_name}_segmentation.png"
    )

    plot_results(
        ecg,
        qrs,
        pred_mask,
        metadata,
        save_path
    )


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":
    main()

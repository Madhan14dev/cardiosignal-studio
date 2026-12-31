import io
import numpy as np
import webdataset as wds

from typing import Dict

from app.core.logger import logger

LOGGER = logger


def load_single_sample(
    tar_path: str,
    sample_index: int = 0
) -> Dict:

    import os
    from pathlib import Path

    if os.name == 'nt' and not tar_path.startswith(('http://', 'https://', 'file:', 'gs://', 's3://')):
        # Prevent leading slash in parsed.path by using "file:D:/..." instead of "file:///D:/..."
        tar_path = "file:" + str(Path(tar_path).absolute()).replace('\\', '/')

    LOGGER.info(
        f"Streaming sample from: {tar_path}"
    )

    dataset = iter(
        wds.WebDataset(
            tar_path,
            shardshuffle=False
        )
    )

    sample = None

    for idx, item in enumerate(dataset):

        if idx == sample_index:

            sample = item

            break

    if sample is None:

        raise IndexError(
            f"sample_index {sample_index} out of range"
        )

    LOGGER.info(
        f"Available sample keys: {list(sample.keys())}"
    )

    if "ecg.npy" not in sample:

        raise ValueError(
            "ecg.npy missing from sample"
        )

    ecg = np.load(
        io.BytesIO(sample["ecg.npy"])
    ).astype(np.float32)

    if ecg.ndim != 1:

        raise ValueError(
            f"Expected 1D ECG signal, got shape {ecg.shape}"
        )

    if len(ecg) == 0:

        raise ValueError(
            "Empty ECG signal"
        )

    LOGGER.info(
        f"ECG shape: {ecg.shape}"
    )

    return {
        "ecg": ecg
    }


def load_ecg_signal(
    tar_path: str,
    sample_index: int = 0
) -> np.ndarray:

    return load_single_sample(
        tar_path,
        sample_index
    )["ecg"]
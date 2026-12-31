#----------------------------------------------
# PCG Preprocessing Module
#----------------------------------------------

import librosa
import numpy as np
import torch

SAMPLE_RATE = 2000
N_MELS = 80
N_FFT = 256
HOP_LENGTH = 96
TARGET_LEN = SAMPLE_RATE * 15


def reflect_pad(y, target_len):
    if len(y) >= target_len:
        return y

    return np.pad(
        y,
        (0, target_len - len(y)),
        mode="reflect"
    )


def compute_logmel(y):

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT
    )

    mel = librosa.power_to_db(mel)

    target_frames = 120

    if mel.shape[1] < target_frames:

        pad = target_frames - mel.shape[1]

        mel = np.pad(
            mel,
            ((0, 0), (0, pad)),
            mode="constant"
        )

    else:
        mel = mel[:, :target_frames]

    return mel


def preprocess_pcg(audio_path):

    y, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE
    )

    y = (
        y - np.mean(y)
    ) / (
        np.std(y) + 1e-6
    )

    y = reflect_pad(y, TARGET_LEN)

    mel = compute_logmel(y)

    tensor = (
        torch.tensor(mel)
        .float()
        .unsqueeze(0)
        .unsqueeze(0)
    )

    return tensor

#----------------------------------------------
# ECG Preprocessing Module
#----------------------------------------------

def preprocess_ecg(ecg: np.ndarray):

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

    return tensor

import torch
from pathlib import Path

# BASE_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]

AUDIO_DIR = str(EXPERIMENT_DIR / "dataset/HS_wav_dataset_fn")
META_JSON = str(EXPERIMENT_DIR / "dataset/meta_map_fn.json")
SPLIT_JSON = str(EXPERIMENT_DIR / "dataset/dataset_split_fn.json")

SAMPLE_RATE = 2000
BATCH_SIZE = 32
window_sec=4
stride_sec=2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

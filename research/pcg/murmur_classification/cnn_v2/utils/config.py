from pathlib import Path
import torch

QUARTZNET_DIR = Path(__file__).resolve().parents[3] / "quartznet_pretraining"

AUDIO_DIR = str(QUARTZNET_DIR / "dataset/HS_wav_dataset_fn")
META_JSON = str(QUARTZNET_DIR / "dataset/meta_map_fn.json")
SPLIT_JSON = str(QUARTZNET_DIR / "dataset/dataset_split_fn.json")

SAMPLE_RATE = 2000
BATCH_SIZE = 32

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

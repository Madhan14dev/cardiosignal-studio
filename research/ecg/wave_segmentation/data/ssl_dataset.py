import glob
import torch
import webdataset as wds
from torch.utils.data import DataLoader
from utils.config import CFG


# =====================================================
# PREPROCESS
# =====================================================

def fix_length(x, target_len=CFG.target_len):

    if x.size(-1) > target_len:
        return x[..., :target_len]

    elif x.size(-1) < target_len:
        pad = target_len - x.size(-1)
        return torch.nn.functional.pad(x, (0, pad))

    return x

def preprocess(sample):

    # -------- EXTRACT --------
    if isinstance(sample, dict):
        x = sample["ecg.npy"]
    else:
        x = sample[0]

    x = torch.tensor(x, dtype=torch.float32)

    # -------- FIX SHAPE --------
    if x.ndim == 1:
        x = x.unsqueeze(0)   # (1, T)

    # -------- FIX LENGTH --------
    x = fix_length(x, CFG.target_len)  # MUST

    return x

# =====================================================
# DATA LOADER
# =====================================================

def build_loader():

    shards = sorted(glob.glob(CFG.shards))
    assert len(shards) > 0, "No shards found"

    dataset = (
        wds.WebDataset(
            shards,
            shardshuffle=5000
        )
        .decode()
        .to_tuple("ecg.npy")
        .map(preprocess)
        .shuffle(5000)
        .batched(CFG.batch_size, partial=False)
    )

    loader = DataLoader(
        dataset,
        batch_size=None,          # IMPORTANT: already batched
        num_workers=CFG.num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    return loader
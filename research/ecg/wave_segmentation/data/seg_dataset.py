import glob
import torch
import webdataset as wds
from torch.utils.data import DataLoader
from utils.config import CFG


# =====================================================
# LENGTH NORMALIZATION
# =====================================================

def fix_length(x, target_len):

    length = x.size(-1)

    if length > target_len:
        return x[..., :target_len]

    elif length < target_len:
        pad = target_len - length
        return torch.nn.functional.pad(x, (0, pad))

    return x


# =====================================================
# VALIDATION (STRICT)
# =====================================================

def validate_sample(ecg, mask):

    if ecg is None or mask is None:
        return False

    if ecg.ndim != 2:
        return False

    if mask.ndim != 1:
        return False

    if ecg.shape[-1] != mask.shape[-1]:
        return False

    if torch.isnan(ecg).any() or torch.isinf(ecg).any():
        return False

    if torch.isnan(mask).any():
        return False

    return True


# =====================================================
# PREPROCESS
# =====================================================

def preprocess(sample):

    try:
        ecg = sample["ecg.npy"]
        mask = sample["mask.npy"]

        ecg = torch.tensor(ecg, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.long)

        # -------- SHAPE --------
        if ecg.ndim == 1:
            ecg = ecg.unsqueeze(0)  # (1, T)

        # -------- FIX LENGTH --------
        ecg = fix_length(ecg, CFG.target_len)
        mask = fix_length(mask.unsqueeze(0), CFG.target_len).squeeze(0)

        # -------- VALIDATION --------
        if not validate_sample(ecg, mask):
            return None

        return ecg, mask

    except Exception:
        return None


# =====================================================
# COLLATE FILTER (IMPORTANT)
# =====================================================

def filter_none(sample):
    return sample is not None


# =====================================================
# BUILD LOADER
# =====================================================

def build_loader(split="train"):

    shards = sorted(glob.glob(CFG.seg_shards[split]))
    assert len(shards) > 0, f"No shards found for {split}"

    is_train = split == "train"

    dataset = (
        wds.WebDataset(
            shards,
            shardshuffle=1000 if is_train else 0,
            empty_check=False
        )
        .decode()
        .shuffle(2000 if is_train else 0)
        .map(preprocess)
        .select(filter_none)   # CRITICAL
        .batched(CFG.batch_size, partial=False)
    )

    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=CFG.num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    return loader
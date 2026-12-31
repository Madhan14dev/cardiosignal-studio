import os
import glob
import torch
import numpy as np
import webdataset as wds
from torch.utils.data import DataLoader

def prepare_phase2_sample(sample):
    ecg, rr, label = sample
    
    MAX_RR = 100
    
    ecg_tensor = torch.from_numpy(ecg).float().unsqueeze(0)
    
    rr_tensor = torch.from_numpy(rr).float()
    
    rr_len = len(rr)
    actual_len = min(rr_len, MAX_RR)
    
    if actual_len > 0:
        valid_rr = rr_tensor[:actual_len]
        valid_rr = (valid_rr - valid_rr.mean()) / (valid_rr.std() + 1e-6)
        rr_tensor[:actual_len] = valid_rr
        rr_tensor[:actual_len] = torch.clamp(rr_tensor[:actual_len], -5, 5)
    
    rr_padded = torch.zeros(MAX_RR)
    rr_padded[:actual_len] = rr_tensor[:actual_len]
    
    label_tensor = torch.tensor(int(label), dtype=torch.long)
    
    return ecg_tensor, rr_padded, actual_len, label_tensor

def create_phase2_loader(base_dir, split='train', batch_size=128, num_workers=4):
    target_datasets = ['mitbih_af', 'paroxysmal_af', 'shdb_af', 'ptbxl', 'mitbih_arrhythmia', 'longterm_af']

    shards = []
    for ds_name in target_datasets:
        pattern = os.path.join(base_dir, ds_name, f"{split}-*.tar")
        found_files = glob.glob(pattern)
        for f in found_files:
            shards.append(f"file:{f.replace(os.sep, '/')}")

    print(f"[*] Found {len(shards)} {split.upper()} shards for Phase 2.")

    if len(shards) == 0:
        raise ValueError("No shards found!")

    # =========================
    # PIPELINE (Epoch-Based)
    # =========================
    dataset = (
        wds.WebDataset(shards, resampled=False, shardshuffle=True)
        .shuffle(10000 if split == "train" else 0)
        .decode()
        .to_tuple("ecg.npy", "rr.npy", "label.cls")
        .map(prepare_phase2_sample)
        .batched(batch_size, partial=False)
    )

    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False
    )

    return loader
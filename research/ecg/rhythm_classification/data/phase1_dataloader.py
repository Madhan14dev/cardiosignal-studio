# import os
# import glob
# import torch
# import webdataset as wds
# import numpy as np
# from torch.utils.data import DataLoader

# ############################################################
# # PREP FUNCTION (Updated for consistency)
# ############################################################
# def prepare_phase1(sample):
#     """
#     Standardizes ECG array into a torch tensor.
#     x shape: (1, 2500)
#     """
#     ecg_array = sample[0] 
#     ecg = torch.from_numpy(ecg_array).float()
#     if ecg.dim() == 1:
#         ecg = ecg.unsqueeze(0)
#     return ecg

# ############################################################
# # MAIN LOADER (Updated for Barlow Twins & Robustness)
# ############################################################
# def create_phase1_loader(base_dir, split='train', batch_size=256, num_workers=4):
#     """
#     WebDataset loader optimized for large-scale ECG SSL.
#     Includes error handling for corrupted shards.
#     """
#     # Updated target datasets based on your latest training script
#     datasets = [
#         'mitbih_af', 'paroxysmal_af', 'shdb_af', 
#         'ptbxl', 'mitbih_arrhythmia', 'longterm_af'
#     ]

#     shards = []
#     for ds in datasets:
#         pattern = os.path.join(base_dir, ds, f"{split}-*.tar")
#         shards += [f"file:{p}" for p in glob.glob(pattern)]

#     print(f"[*] Found {len(shards)} {split.upper()} shards")

#     # The Barlow Twins structure doesn't require a change to the data shape,
#     # but we add error handling to prevent "unexpected end of data" crashes.
#     dataset = (
#         wds.WebDataset(
#             shards, 
#             resampled=(split == "train"), 
#             shardshuffle=(split == "train"),
#             handler=wds.ignore_and_continue # Skip corrupt tar records
#         )
#         .decode(handler=wds.ignore_and_continue) # Skip decoding errors
#         .to_tuple("ecg.npy") 
#         .map(lambda x: (torch.from_numpy(x[0]).float().unsqueeze(0),)) 
#         .shuffle(5000 if split == "train" else 0)
#         .batched(batch_size, partial=False)
#     )

#     loader = DataLoader(
#         dataset,
#         batch_size=None, # WebDataset handles batching via .batched()
#         num_workers=num_workers,
#         pin_memory=True,
#         prefetch_factor=4 if num_workers > 0 else None,
#         persistent_workers=True if num_workers > 0 else False
#     )

#     return loader

import os
import glob
import torch
import webdataset as wds
import numpy as np
from torch.utils.data import DataLoader

############################################################
# FIXED-LENGTH SIGNAL PROCESSOR
############################################################
def process_ecg(sample, target_len=2500):
    """
    Standardizes ECG array into a torch tensor of fixed length.
    Ensures batching compatibility for WebDataset collation.
    """
    # sample[0] is the ecg.npy data
    data = torch.from_numpy(sample[0]).float()
    
    # Ensure 1D signal before padding/cropping
    if data.dim() > 1:
        data = data.squeeze()

    current_len = data.shape[-1]
    
    # 1. Handle signals that are too long (Central or Random Crop)
    if current_len > target_len:
        data = data[:target_len]
    
    # 2. Handle signals that are too short (Zero Padding)
    elif current_len < target_len:
        pad_len = target_len - current_len
        data = torch.nn.functional.pad(data, (0, pad_len))
        
    # Return as (1, 2500) tuple for WebDataset mapping
    return (data.unsqueeze(0),)

############################################################
# MAIN LOADER
############################################################
def create_phase1_loader(base_dir, split='train', batch_size=256, num_workers=4):
    """
    WebDataset loader optimized for large-scale ECG SSL.
    Updated with shape standardization and error handling.
    """
    import glob
    import inspect
    print("LOADED FROM:", inspect.getfile(create_phase1_loader))

    # Target datasets including your latest AF-specific sources
    datasets = [
        'mitbih_af', 'paroxysmal_af', 'shdb_af', 
        'ptbxl', 'mitbih_arrhythmia', 'longterm_af'
    ]

    shards = []
    for ds in datasets:
        pattern = os.path.join(base_dir, ds, f"{split}-*.tar")
        shards += [f"file:{p}" for p in glob.glob(pattern)]

    print(f"[*] Found {len(shards)} {split.upper()} shards")

    # Pipeline configuration
    dataset = (
        wds.WebDataset(
            shards, 
            resampled=(split == "train"), 
            handler=wds.ignore_and_continue # Skip corrupt files
        )
        .decode(handler=wds.ignore_and_continue)
        .to_tuple("ecg.npy") 
        .map(process_ecg) # FIX: Standardize signal length to 2500
        .shuffle(5000 if split == "train" else 0)
        .batched(batch_size, partial=False)
    )

    loader = DataLoader(
        dataset,
        batch_size=None, # batch_size handled by WebDataset .batched()
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False
    )

    return loader
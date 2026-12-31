# import torch
# import webdataset as wds
# import numpy as np

# # =====================================================
# # CONFIG
# # =====================================================

# TARGET_LENGTH = 3750   # 15 sec @ 250 Hz

# # =====================================================
# # COLLATE FUNCTION
# # =====================================================

# def collate_fn(batch):
#     ecg = torch.stack([b[0] for b in batch])
#     mask = torch.stack([b[1] for b in batch])
#     return ecg, mask

# # =====================================================
# # DATASET LOADER
# # =====================================================

# def build_ecg_dataloader(shard_pattern, batch_size, shuffle=True, num_workers=8):

#     dataset = (
#         wds.WebDataset(shard_pattern, shardshuffle=shuffle)
#         .decode()
#         .to_tuple("ecg.npy", "qrs_mask.npy")
#         .map(preprocess_sample)
#     )

#     loader = torch.utils.data.DataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle=False,
#         num_workers=num_workers,
#         collate_fn=collate_fn,
#         pin_memory=True,
#         persistent_workers = True,
#         prefetch_factor = 4
#     )

#     return loader


# # =====================================================
# # PREPROCESS
# # =====================================================

# def preprocess_sample(sample):
#     ecg, mask = sample

#     # convert to numpy if needed
#     ecg = np.array(ecg, dtype=np.float32)
#     mask = np.array(mask, dtype=np.float32)

#     # ensure length
#     if len(ecg) != TARGET_LENGTH:
#         ecg = fix_length(ecg, TARGET_LENGTH)
#         mask = fix_length(mask, TARGET_LENGTH)

#     # normalize (already done, but safe)
#     ecg = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-6)

#     ecg = torch.tensor(ecg).unsqueeze(0)   # (1, T)
#     mask = torch.tensor(mask)              # (T)

#     return ecg, mask


# def fix_length(x, target_len):
#     if len(x) < target_len:
#         pad = target_len - len(x)
#         return np.pad(x, (0, pad))
#     return x[:target_len]

import torch
import webdataset as wds
import numpy as np

# =====================================================
# CONFIG
# =====================================================

TARGET_LENGTH = 3750   # 15 sec @ 250 Hz

# =====================================================
# DATASET LOADER
# =====================================================

def build_ecg_dataloader(shard_pattern, batch_size, shuffle=True, num_workers=8):

    dataset = (
        wds.WebDataset(
            shard_pattern,
            shardshuffle= shuffle  # ✅ FIXED
        )
        .shuffle(5000)                             # sample-level shuffle
        .decode("numpy")                           # ✅ faster
        .to_tuple("ecg.npy", "qrs_mask.npy")
        .map(preprocess_sample)
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,                     # ✅ move batching here
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    return loader

# =====================================================
# PREPROCESS
# =====================================================

def preprocess_sample(sample):
    ecg, mask = sample

    ecg = np.asarray(ecg, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)

    if len(ecg) != TARGET_LENGTH:
        ecg = fix_length(ecg, TARGET_LENGTH)
        mask = fix_length(mask, TARGET_LENGTH)

    ecg = torch.from_numpy(ecg).unsqueeze(0)
    mask = torch.from_numpy(mask)

    return ecg, mask


def fix_length(x, target_len):
    if len(x) < target_len:
        return np.pad(x, (0, target_len - len(x)))
    return x[:target_len]
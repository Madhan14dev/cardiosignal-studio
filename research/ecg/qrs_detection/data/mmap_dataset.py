import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import glob
import os

class ECGMmapDataset(Dataset):
    def __init__(self, base_dir, seq_len=3750):
        self.base_dir = base_dir
        self.seq_len = seq_len

        count = np.load(f"{base_dir}/mmap_count.npy")[0]
        self.n = int(count)

        self.ecg_files = sorted(glob.glob(f"{base_dir}/ecg_train_*.npy"))
        self.qrs_files = sorted(glob.glob(f"{base_dir}/qrs_train_*.npy"))

        self.ecg_data = [np.load(f, mmap_mode='r') for f in self.ecg_files]
        self.qrs_data = [np.load(f, mmap_mode='r') for f in self.qrs_files]

        self.cumsum = np.cumsum([0] + [d.shape[0] for d in self.ecg_data])

    def __len__(self):
        return self.n

    def _get_file_idx(self, idx):
        file_idx = np.searchsorted(self.cumsum, idx, side='right') - 1
        sample_idx = idx - self.cumsum[file_idx]
        return file_idx, int(sample_idx)

    def __getitem__(self, idx):
        file_idx, sample_idx = self._get_file_idx(idx)
        x = torch.from_numpy(self.ecg_data[file_idx][sample_idx].copy()).unsqueeze(0)
        qrs = torch.from_numpy(self.qrs_data[file_idx][sample_idx].copy())
        return x, qrs


def build_mmap_loader(base_dir, batch_size=64, num_workers=12):
    dataset = ECGMmapDataset(base_dir)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=8,
        drop_last=True,
    )
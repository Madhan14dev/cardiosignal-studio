import torch
import webdataset as wds
import numpy as np

TARGET_LENGTH = 3750

def fast_preprocess(sample):
    try:
        ecg = sample[0]
        ecg = np.asarray(ecg, dtype=np.float32)

        if ecg.ndim == 0 or len(ecg) == 0:
            return None

        # Pre-allocate a zeroed array of target length for faster padding
        processed_ecg = np.zeros(TARGET_LENGTH, dtype=np.float32)
        
        # Determine the length to copy (handle truncation if necessary)
        length_to_copy = min(len(ecg), TARGET_LENGTH)
        
        # Copy the data directly
        processed_ecg[:length_to_copy] = ecg[:length_to_copy]

        return torch.from_numpy(processed_ecg).unsqueeze(0)

    except Exception as e:
        print(f"Dataset Exception: {e}") 
        return None

def filter_none(sample):
    return sample is not None

def build_ssl_dataset(shard_pattern, shuffle=True, buffer=5000, batch_size=64):
    dataset = wds.WebDataset(
        shard_pattern,
        shardshuffle=5000 if shuffle else 0,
        handler=wds.ignore_and_continue,
        empty_check=False
    )

    dataset = dataset.shuffle(buffer)

    dataset = (
        dataset
        .decode(handler=wds.ignore_and_continue)
        .to_tuple("ecg.npy")
        .map(fast_preprocess)
        .select(filter_none)
        .batched(batch_size, partial=False)
    )

    return dataset
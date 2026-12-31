from pathlib import Path
import numpy as np
import webdataset as wds
import glob
import os

BASE = str(Path(__file__).resolve().parent)
DATASETS = ["longterm_af", "mitbih_af", "shdb_af", "mitbih_arrhythmia", "ptbxl", "paroxysmal_af"]
SEQ_LEN = 3750
CHUNK_SIZE = 100000

print("Counting total samples...")
idx = 0
for ds in DATASETS:
    pattern = f"{BASE}/dataset/ecg_dataset_res_2/{ds}/train-*.tar"
    shards = sorted(glob.glob(pattern))
    dataset = (
        wds.WebDataset(shards, handler=wds.ignore_and_continue)
        .decode()
        .to_tuple("ecg.npy", "qrs_mask.npy", "source.txt")
    )
    for seg, qrs_mask, source in dataset:
        idx += 1
print(f"Total samples: {idx}")
N = idx

ecg_chunks = []
qrs_chunks = []
idx = 0

print("Writing data in chunks...")
for ds in DATASETS:
    pattern = f"{BASE}/dataset/ecg_dataset_res_2/{ds}/train-*.tar"
    shards = sorted(glob.glob(pattern))
    dataset = (
        wds.WebDataset(shards, handler=wds.ignore_and_continue)
        .decode()
        .to_tuple("ecg.npy", "qrs_mask.npy", "source.txt")
    )
    for seg, qrs_mask, source in dataset:
        ecg = seg[:SEQ_LEN] if len(seg) >= SEQ_LEN else np.pad(seg, (0, SEQ_LEN - len(seg)))
        qrs = np.asarray(qrs_mask, dtype=np.int8)[:SEQ_LEN]

        ecg_chunks.append(ecg)
        qrs_chunks.append(qrs)
        idx += 1

        if idx % CHUNK_SIZE == 0:
            ecg_arr = np.stack(ecg_chunks, axis=0)
            qrs_arr = np.stack(qrs_chunks, axis=0)
            np.save(f"{BASE}/ecg_train_{idx // CHUNK_SIZE}.npy", ecg_arr)
            np.save(f"{BASE}/qrs_train_{idx // CHUNK_SIZE}.npy", qrs_arr)
            print(f"  {idx}/{N} written")
            ecg_chunks = []
            qrs_chunks = []

    del dataset
    del shards

if ecg_chunks:
    ecg_arr = np.stack(ecg_chunks, axis=0)
    qrs_arr = np.stack(qrs_chunks, axis=0)
    np.save(f"{BASE}/ecg_train_{N // CHUNK_SIZE + 1}.npy", ecg_arr)
    np.save(f"{BASE}/qrs_train_{N // CHUNK_SIZE + 1}.npy", qrs_arr)

np.save(f"{BASE}/mmap_count.npy", np.array([idx]))
print(f"Done. Wrote {idx} samples.")

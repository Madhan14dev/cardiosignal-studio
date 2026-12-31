from pathlib import Path
import os
import glob
import tarfile
import logging

# Assuming BASE_DIR and TRAIN_DATASETS are defined in your config
logger = logging.getLogger(__name__)
TRAIN_DATASETS = ["mitbih_af", "shdb_af"]
BASE_DIR = str(Path(__file__).resolve().parent)
def count_samples(shard_paths):
    """
    Opens each tar shard and counts files ending in '.dat'.
    Optimization: Only pulls the member list without extracting.
    """
    total = 0
    logger.info(f"Counting samples across {len(shard_paths)} shards...")
    
    for path in shard_paths:
        try:
            with tarfile.open(path, "r") as tar:
                # getnames() is faster than getmembers()
                names = tar.getnames()
                # Count files ending in .dat (the actual ECG data signals)
                samples_in_shard = sum(1 for n in names if n.endswith('.ecg.npy'))
                total += samples_in_shard
        except Exception as e:
            logger.error(f"Could not read shard {path}: {e}")
            
    return total

def collect_shards():
    train_shards = []
    val_shards = []
    test_shards = []
    
    for ds in TRAIN_DATASETS:
        pattern = os.path.join(BASE_DIR, f"dataset/ecg_dataset_res_2/{ds}/*.tar")
        found = sorted(glob.glob(pattern))
        logger.info(f"{ds}: {len(found)} shards found")
        
        for f in found:
            fname = os.path.basename(f)
            if fname.startswith('train-'):
                train_shards.append(f)
            elif fname.startswith('val-'):
                val_shards.append(f)
            elif fname.startswith('test-'):
                test_shards.append(f)
            else:
                test_shards.append(f)

    if not train_shards and not test_shards:
        raise FileNotFoundError(f"No shards found in {BASE_DIR}")
    return train_shards, val_shards, test_shards

# --- EXECUTION ---
if __name__ == "__main__":
    train_shards, val_shards, test_shards = collect_shards()
    
    total_train = count_samples(train_shards)
    total_val = count_samples(val_shards) if val_shards else 0
    total_test = count_samples(test_shards)
    
    print(f"\n{'='*50}")
    print(f"Dataset Split Summary")
    print(f"{'='*50}")
    print(f"Train Shards:  {len(train_shards)}")
    print(f"Train Samples: {total_train}")
    print(f"Train Steps:   {total_train // 128}")
    print(f"{'-'*50}")
    print(f"Val Shards:    {len(val_shards)}")
    print(f"Val Samples:  {total_val}")
    print(f"Val Steps:    {total_val // 128}")
    print(f"{'-'*50}")
    print(f"Test Shards:   {len(test_shards)}")
    print(f"Test Samples: {total_test}")
    print(f"Test Steps:   {total_test // 128}")
    print(f"{'='*50}")

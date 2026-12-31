import json
import os
import logging

# Setup logging for data verification
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------
# CORE LOADING
# ---------------------------------------------------

def load_dataset_split(split_json_path):
    """Loads the master split JSON file with UTF-8 encoding."""
    if not os.path.exists(split_json_path):
        raise FileNotFoundError(f"Split file not found: {split_json_path}")

    with open(split_json_path, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------------------------------------------------
# PHASE 1: SSL / BARLOW TWINS UTILITIES
# ---------------------------------------------------

def get_phase1_unlabeled_pool(split_json_path, audio_dir, verify_disk=True):
    """
    Combines all metadata (train, val, test) into a single pool for SSL.
    Barlow Twins learns better from larger, diverse unlabeled pools.
    """
    split_data = load_dataset_split(split_json_path)
    combined_meta = {}
    
    # Merge all segments regardless of their assigned split
    for section in ["train", "val", "test"]:
        if section in split_data:
            combined_meta.update(split_data[section])
            
    if verify_disk:
        return _verify_metadata_on_disk(combined_meta, audio_dir)
    
    return combined_meta

# ---------------------------------------------------
# PHASE 2: SUPERVISED CLASSIFICATION UTILITIES
# ---------------------------------------------------

def get_dataset_by_split(split_type, split_json_path, audio_dir=None):
    """
    Get metadata for 'train', 'val', or 'test'.
    Optionally verifies files exist on disk to prevent DataLoader crashes.
    """
    if split_type not in ["train", "val", "test"]:
        raise ValueError(f"Invalid split_type: {split_type}")

    split_data = load_dataset_split(split_json_path)
    meta = split_data.get(split_type, {})

    if audio_dir:
        return _verify_metadata_on_disk(meta, audio_dir)
    
    return meta

def get_split_by_source(split_type, split_json_path, source_name):
    """
    Filters a split for a specific dataset (e.g., 'circor' or 'pascal').
    Useful for checking cross-dataset generalization.
    """
    data = get_dataset_by_split(split_type, split_json_path)
    return {f: m for f, m in data.items() if m.get('source') == source_name}

# ---------------------------------------------------
# INTERNAL HELPERS
# ---------------------------------------------------

def _verify_metadata_on_disk(meta_dict, audio_dir):
    """
    Internal check to ensure JSON entries match physical files.
    Prevents 'FileNotFound' or 'Unexpected end of data' during training.
    """
    verified = {}
    missing_count = 0
    
    for fname, info in meta_dict.items():
        if os.path.exists(os.path.join(audio_dir, fname)):
            verified[fname] = info
        else:
            missing_count += 1
            
    if missing_count > 0:
        logger.warning(f"Skipped {missing_count} files not found in {audio_dir}")
        
    return verified

# ---------------------------------------------------
# DIAGNOSTICS
# ---------------------------------------------------

def print_dataset_summary(split_json_path):
    """Prints a high-level breakdown of the consolidated PCG dataset."""
    split_data = load_dataset_split(split_json_path)
    info = split_data.get("info", {})
    dist = split_data.get("source_distribution", {})

    print("\n" + "="*30)
    print(" PCG DATASET SUMMARY")
    print("="*30)
    print(f"Total Samples: {info.get('total_samples', 'N/A')}")
    print(f"Structure: {list(split_data.keys())}")
    
    for split in ["train", "val", "test"]:
        print(f"\n[{split.upper()}] Count: {info.get(f'{split}_count', 0)}")
        sources = dist.get(split, {})
        for src, count in sources.items():
            print(f"  - {src}: {count}")
    print("="*30 + "\n")
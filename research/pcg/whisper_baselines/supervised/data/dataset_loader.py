import json
import os


# ---------------------------------------------------
# LOAD FULL SPLIT JSON
# ---------------------------------------------------

def load_dataset_split(split_json_path):
    """
    Load dataset split JSON file.

    Returns:
        dict with keys: train, val, test, info, source_distribution
    """
    if not os.path.exists(split_json_path):
        raise FileNotFoundError(f"Split file not found: {split_json_path}")

    with open(split_json_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    return split_data


# ---------------------------------------------------
# GET SPECIFIC SPLIT
# ---------------------------------------------------

def get_dataset_by_split(split_type="train", split_json_path=None):
    """
    Get dataset metadata for a specific split.

    Args:
        split_type: 'train', 'val', or 'test'
        split_json_path: path to dataset_split.json

    Returns:
        dict:
        {
            "file.wav": {"label": 0, "source": "circor"},
            ...
        }
    """

    if split_json_path is None:
        raise ValueError("split_json_path must be provided")

    if split_type not in ["train", "val", "test"]:
        raise ValueError(f"Invalid split_type: {split_type}")

    split_data = load_dataset_split(split_json_path)

    if split_type not in split_data:
        raise KeyError(f"{split_type} not found in split JSON")

    return split_data[split_type]


# ---------------------------------------------------
# OPTIONAL: GET LABELS ONLY
# ---------------------------------------------------

def get_labels_by_split(split_type="train", split_json_path=None):
    """
    Get only labels for a split.

    Returns:
        dict: {filename: label}
    """
    data = get_dataset_by_split(split_type, split_json_path)
    return {fname: meta["label"] for fname, meta in data.items()}


# ---------------------------------------------------
# OPTIONAL: PRINT SPLIT INFO
# ---------------------------------------------------

def print_split_info(split_json_path):
    split_data = load_dataset_split(split_json_path)

    info = split_data.get("info", {})
    print("\nDataset Split Info")
    print("----------------------")
    print(f"Total samples: {info.get('total_samples', 'N/A')}")
    print(f"Train: {info.get('train_count', 'N/A')}")
    print(f"Val:   {info.get('val_count', 'N/A')}")
    print(f"Test:  {info.get('test_count', 'N/A')}")

    print("\nSource Distribution")
    print("----------------------")

    dist = split_data.get("source_distribution", {})
    for split in ["train", "val", "test"]:
        print(f"\n{split.upper()}:")
        for src, count in dist.get(split, {}).items():
            print(f"  {src}: {count}")
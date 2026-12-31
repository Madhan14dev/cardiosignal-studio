from pathlib import Path
import os
import shutil
import json
import pandas as pd
import random
import logging
from collections import Counter
from sklearn.model_selection import train_test_split
import librosa
import numpy as np
import soundfile as sf

try:
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

try:
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

# =====================================================
# LOGGING SETUP
# =====================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =====================================================
# CONFIG
# =====================================================

ROOT = str(Path(__file__).resolve().parents[2] / "supervised" / "dataset/HS_DS")
EXCEL_FILE = os.path.join(ROOT, "CAS Dataset consolidation.xlsx")

OUT_AUDIO_DIR = os.path.join(ROOT, "HS_wav_dataset_v1")
os.makedirs(OUT_AUDIO_DIR, exist_ok=True)

CIRCOR_DIR     = os.path.join(ROOT, "Circor-training")
CMDS_DIR       = os.path.join(ROOT, "CMDS-training")
BMD_DIR        = os.path.join(ROOT, "BMD-training")
PASCAL_DIR     = os.path.join(ROOT, "Pascal-training")
YASEAN_DIR     = os.path.join(ROOT, "Yasean-training")

META_OUT = os.path.join(ROOT, "meta_map_v1.json")
SPLIT_OUT = os.path.join(ROOT, "dataset_split_v1.json")

# Audio configuration
MAX_AUDIO_DURATION = 15  # Maximum duration per chunk in seconds
TARGET_SAMPLE_RATE = 2000  # Target sample rate for all audio (resample during loading)

# Dataset split ratios
TRAIN_SPLIT = 0.8      # 80% training
VAL_SPLIT = 0.1        # 10% validation
TEST_SPLIT = 0.1       # 10% test

# =====================================================
# HELPERS
# =====================================================

def normalize_murmur(val):
    if pd.isna(val):
        return None
    v = str(val).strip().lower()

    if v in ["present", "yes", "1", "true"]:
        return 1
    if v in ["absent", "no", "0", "normal", "false"]:
        return 0
    return None

# =====================================================
# AUDIO VALIDATION & SPLITTING
# =====================================================
# AUDIO VALIDATION
# =====================================================

def validate_audio(path):
    """
    Validate if audio file can be loaded and contains data.
    
    Args:
        path: Path to audio file
    
    Returns:
        bool: True if audio is valid, False otherwise
    """
    if not HAS_LIBROSA:
        logger.warning("librosa not installed. Skipping audio validation.")
        return os.path.exists(path)
    
    try:
        y, sr = librosa.load(path, sr=None)
        is_valid = len(y) > 0
        if not is_valid:
            logger.warning(f"Audio file is empty: {path}")
        return is_valid
    except Exception as e:
        logger.warning(f"Failed to load audio {path}: {str(e)}")
        return False


def split_audio_into_chunks(src, dst_dir, prefix, max_duration_sec=15):
    """
    Split audio into chunks of max_duration_sec and save to destination directory.
    Files already shorter than max_duration_sec are saved as-is with prefix.
    
    Args:
        src: Source audio path
        dst_dir: Destination directory
        prefix: Prefix for output filenames (e.g., "circor")
        max_duration_sec: Max chunk duration in seconds
    
    Returns:
        list: Tuples of (chunk_filename, duration_seconds) for all created chunks
    """
    if not HAS_LIBROSA or not HAS_SOUNDFILE:
        logger.warning("librosa or soundfile not installed. Cannot split audio.")
        return []
    
    try:
        y, orig_sr = librosa.load(src, sr=TARGET_SAMPLE_RATE)
        
        if len(y) == 0:
            logger.warning(f"Audio file is empty: {src}")
            return []
        
        y = y / (np.abs(y).max() + 1e-6)
        
        total_duration = len(y) / TARGET_SAMPLE_RATE
        
        # If audio is within max duration, save as-is with prefix
        if total_duration <= max_duration_sec:
            base_name = os.path.basename(src)
            chunk_name = f"{prefix}_{base_name}"
            chunk_path = os.path.join(dst_dir, chunk_name)
            sf.write(chunk_path, y, TARGET_SAMPLE_RATE)
            logger.info(f"Audio within limit: {chunk_name} ({total_duration:.2f}s) [orig_sr={orig_sr}]")
            return [(chunk_name, total_duration)]
        
        # Split into chunks
        chunk_samples = int(TARGET_SAMPLE_RATE * max_duration_sec)
        chunks = []
        chunk_idx = 0
        
        base_name = os.path.splitext(os.path.basename(src))[0]
        ext = os.path.splitext(src)[1]
        
        for start_sample in range(0, len(y), chunk_samples):
            end_sample = min(start_sample + chunk_samples, len(y))
            chunk = y[start_sample:end_sample]
            chunk_duration = len(chunk) / TARGET_SAMPLE_RATE
            
            # Create chunk filename with index
            chunk_name = f"{prefix}_{base_name}_chunk{chunk_idx}{ext}"
            chunk_path = os.path.join(dst_dir, chunk_name)
            
            # Save chunk
            sf.write(chunk_path, chunk, TARGET_SAMPLE_RATE)
            chunks.append((chunk_name, chunk_duration))
            
            logger.info(f"Created chunk {chunk_idx}: {chunk_name} ({chunk_duration:.2f}s)")
            chunk_idx += 1
        
        logger.info(f"Split {src} into {len(chunks)} chunks (total: {total_duration:.2f}s)")
        return chunks
    
    except Exception as e:
        logger.error(f"Failed to split audio {src}: {e}")
        return []


def process_dataset_with_splitting(df, src_dir, prefix, meta, 
                                    file_col, format_col=None, folder_col=None, 
                                    recursive=False, max_duration_sec=15):
    """
    Process dataset with audio splitting support.
    Handles different dataset structures (with/without subfolders, format columns, etc.)
    
    Args:
        df: DataFrame with audio files
        src_dir: Directory containing audio files
        prefix: Prefix for output filenames (e.g., "circor")
        meta: Metadata dictionary to update
        file_col: Column name for audio filename
        format_col: Column name for file format (optional, for CMDS)
        folder_col: Column name for subfolder (optional, for PASCAL/YASEAN)
        recursive: Whether to search recursively for files (for BMD)
        max_duration_sec: Max duration per chunk
    
    Returns:
        int: Number of samples processed (including split chunks)
    """
    count = 0
    
    for _, r in df.iterrows():
        label = normalize_murmur(r["Murmur"])
        if label is None:
            continue
        
        # Build source path based on dataset structure
        try:
            if recursive:  # BMD: recursive search
                import glob
                wav = str(r[file_col]).strip().replace("\xa0", "")
                if not wav.lower().endswith(".wav"):
                    wav += ".wav"
                
                matches = glob.glob(
                    os.path.join(src_dir, "**", wav),
                    recursive=True
                )
                src = matches[0] if matches else None
            
            elif format_col:  # CMDS: has format column
                hid = str(r[file_col]).strip()
                fmt = str(r[format_col]).strip().lower()
                if not fmt.startswith("."):
                    fmt = "." + fmt
                src = os.path.join(src_dir, hid + fmt)
            
            elif folder_col:  # PASCAL/YASEAN: has subfolder column
                folder = str(r[folder_col]).strip()
                wav = str(r[file_col]).strip()
                src = os.path.join(src_dir, folder, wav)
            
            else:  # CIRCOR: flat structure
                wav = str(r[file_col]).strip()
                src = os.path.join(src_dir, wav)
            
            if src is None or not os.path.isfile(src):
                logger.debug(f"{prefix.upper()} file not found: {src}")
                continue
            
            # Validate audio
            if not validate_audio(src):
                logger.warning(f"{prefix.upper()} audio validation failed: {src}")
                continue
            
            # Split audio into chunks
            chunks = split_audio_into_chunks(src, OUT_AUDIO_DIR, prefix, max_duration_sec)
            
            # Add each chunk to metadata with same label
            # Filter out chunks shorter than 1 second
            for chunk_name, chunk_duration in chunks:
                if chunk_duration < 1.0:
                    continue
                meta[chunk_name] = {
                    "label": label,
                    "source": prefix,
                    "duration": chunk_duration,
                    "original_file": os.path.basename(src)
                }
                count += 1
        
        except Exception as e:
            logger.error(f"Error processing {prefix} row: {e}")
            continue
    
    return count

# =====================================================
# DATASET SPLIT FUNCTION
# =====================================================

def split_dataset(meta, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_seed=42):
    """
    Split dataset into train, validation, and test sets with stratification by label and source.
    Ensures balanced representation of each dataset source in all splits.
    
    Args:
        meta: Dictionary mapping filename to {"label": label, "source": source_name}
        train_ratio: Fraction for training (default 0.8)
        val_ratio: Fraction for validation (default 0.1)
        test_ratio: Fraction for testing (default 0.1)
        random_seed: Random seed for reproducibility
    
    Returns:
        Dictionary with split information for all samples
    """
    random.seed(random_seed)
    
    filenames = list(meta.keys())
    
    # Create stratification labels combining label and source for balanced splits
    strata = [f"{meta[f]['label']}_{meta[f]['source']}" for f in filenames]
    
    # First split: separate test set (10%)
    train_val, test = train_test_split(
        filenames,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=strata if len(set(strata)) > 1 else None
    )
    
    # Second split: split remaining into train (80%) and val (10%)
    # Adjust ratio: val should be 10% of original, so val/(train+val) = 0.1/0.9 ≈ 0.111
    val_adjusted_ratio = val_ratio / (1 - test_ratio)
    train_val_strata = [f"{meta[f]['label']}_{meta[f]['source']}" for f in train_val]
    train, val = train_test_split(
        train_val,
        test_size=val_adjusted_ratio,
        random_state=random_seed,
        stratify=train_val_strata if len(set(train_val_strata)) > 1 else None
    )
    
    # Create split mapping with full metadata
    split_map = {
        "train": {f: meta[f] for f in train},
        "val": {f: meta[f] for f in val},
        "test": {f: meta[f] for f in test},
        "info": {
            "total_samples": len(meta),
            "train_count": len(train),
            "val_count": len(val),
            "test_count": len(test),
            "train_ratio": len(train) / len(meta),
            "val_ratio": len(val) / len(meta),
            "test_ratio": len(test) / len(meta),
            "random_seed": random_seed,
            "stratified_by": "label_and_source",
            "max_audio_duration": MAX_AUDIO_DURATION
        }
    }
    
    # Calculate source distribution for each split
    split_map["source_distribution"] = {}
    for split_name in ["train", "val", "test"]:
        sources = {}
        for f in split_map[split_name]:
            source = split_map[split_name][f]["source"]
            sources[source] = sources.get(source, 0) + 1
        split_map["source_distribution"][split_name] = sources
    
    return split_map

# =====================================================
# BALANCE STATISTICS
# =====================================================

def print_class_balance(meta, title="Class Balance"):
    """
    Print class distribution in dataset.
    
    Args:
        meta: Dictionary mapping filename to {"label": label, "source": source}
        title: Title for the balance report
    """
    labels = [meta[f]["label"] for f in meta]
    label_counts = Counter(labels)
    
    print(f"\n{title}")
    print("=" * 60)
    print(f"{'Label':<20} {'Count':>15} {'Percentage':>15}")
    print("-" * 60)
    total = len(labels)
    for label in sorted(label_counts.keys()):
        count = label_counts[label]
        percentage = (count / total) * 100
        label_name = "Present (1)" if label == 1 else "Absent (0)"
        print(f"{label_name:<20} {count:>15} {percentage:>14.2f}%")
    print("=" * 60)

def print_source_label_balance(meta, title="Source-Label Balance"):
    """
    Print cross-tabulation of datasets and labels.
    
    Args:
        meta: Dictionary mapping filename to {"label": label, "source": source}
        title: Title for the balance report
    """
    sources_labels = []
    for f in meta:
        sources_labels.append((meta[f]["source"], meta[f]["label"]))
    
    # Create cross-tabulation
    sources = sorted(set(m[0] for m in sources_labels))
    labels_set = sorted(set(m[1] for m in sources_labels))
    
    print(f"\n{title}")
    print("=" * 80)
    print(f"{'Dataset':<15}", end="")
    for label in labels_set:
        label_name = "Absent (0)" if label == 0 else "Present (1)"
        print(f"{label_name:>15}", end="")
    print(f"{'Total':>15}")
    print("-" * 80)
    
    for source in sources:
        print(f"{source:<15}", end="")
        row_total = 0
        for label in labels_set:
            count = sum(1 for s, l in sources_labels if s == source and l == label)
            print(f"{count:>15}", end="")
            row_total += count
        print(f"{row_total:>15}")
    
    print("-" * 80)
    print(f"{'Total':<15}", end="")
    for label in labels_set:
        count = sum(1 for s, l in sources_labels if l == label)
        print(f"{count:>15}", end="")
    print(f"{len(meta):>15}")
    print("=" * 80)

# =====================================================
# DATA LOADING FUNCTION FOR TRAINING
# =====================================================

def load_dataset_split(split_json_path=None):
    """
    Load the dataset split from JSON file for training.
    
    Args:
        split_json_path: Path to the split JSON file. If None, uses default SPLIT_OUT path.
    
    Returns:
        Dictionary with 'train', 'val', 'test' keys containing {filename: {"label": label, "source": source}} mappings
    """
    if split_json_path is None:
        split_json_path = SPLIT_OUT
    
    if not os.path.exists(split_json_path):
        raise FileNotFoundError(f"Split file not found: {split_json_path}")
    
    with open(split_json_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    
    return split_data

def get_dataset_by_split(split_type="train", split_json_path=None):
    """
    Get dataset for a specific split (train, val, or test).
    
    Args:
        split_type: One of 'train', 'val', or 'test'
        split_json_path: Path to the split JSON file. If None, uses default SPLIT_OUT path.
    
    Returns:
        Dictionary mapping filename to {"label": label, "source": source} for the specified split
    """
    if split_type not in ["train", "val", "test"]:
        raise ValueError(f"split_type must be 'train', 'val', or 'test', got {split_type}")
    
    split_data = load_dataset_split(split_json_path)
    return split_data[split_type]

def get_labels_by_split(split_type="train", split_json_path=None):
    """
    Get just the labels (without metadata) for a specific split.
    Useful for quick access to labels only.
    
    Args:
        split_type: One of 'train', 'val', or 'test'
        split_json_path: Path to the split JSON file. If None, uses default SPLIT_OUT path.
    
    Returns:
        Dictionary mapping filename to label (int) for the specified split
    """
    split_data = get_dataset_by_split(split_type, split_json_path)
    return {f: data["label"] for f, data in split_data.items()}

# =====================================================
# MAIN BUILD FUNCTION
# =====================================================

def build_dataset():
    logger.info("Starting dataset build process...")
    logger.info(f"Maximum audio duration per chunk: {MAX_AUDIO_DURATION}s")
    
    # Check dependencies
    if not HAS_LIBROSA:
        logger.error("librosa not installed. Install with: pip install librosa")
        raise ImportError("librosa is required")
    if not HAS_SOUNDFILE:
        logger.error("soundfile not installed. Install with: pip install soundfile")
        raise ImportError("soundfile is required")
    
    meta = {}
    xls = pd.ExcelFile(EXCEL_FILE)

    # ------------------ CIRCOR ------------------
    logger.info("Processing CIRCOR dataset...")
    cir = pd.read_excel(xls, "CIRCOR2015-HS")
    circor_count = process_dataset_with_splitting(
        cir, CIRCOR_DIR, "circor", meta,
        file_col="Wav_file",
        max_duration_sec=MAX_AUDIO_DURATION
    )
    logger.info(f"CIRCOR: {circor_count} samples processed (with splitting)")

    # ------------------ CMDS ------------------
    logger.info("Processing CMDS dataset...")
    cmds = pd.read_excel(xls, "CMDS-HS")
    cmds_count = process_dataset_with_splitting(
        cmds, CMDS_DIR, "cmds", meta,
        file_col="Heart Sound ID",
        format_col="File Format",
        max_duration_sec=MAX_AUDIO_DURATION
    )
    logger.info(f"CMDS: {cmds_count} samples processed (with splitting)")

    # ------------------ BMD ------------------
    logger.info("Processing BMD dataset...")
    bmd = pd.read_excel(xls, "BMD-HS")
    bmd_count = process_dataset_with_splitting(
        bmd, BMD_DIR, "bmd", meta,
        file_col="Wav_file",
        recursive=True,
        max_duration_sec=MAX_AUDIO_DURATION
    )
    logger.info(f"BMD: {bmd_count} samples processed (with splitting)")

    # ------------------ PASCAL (WITH SUBFOLDER) ------------------
    logger.info("Processing PASCAL dataset...")
    pas = pd.read_excel(xls, "Pascal-HS")
    pascal_count = process_dataset_with_splitting(
        pas, PASCAL_DIR, "pascal", meta,
        file_col="Wav_file",
        folder_col="folder_name",
        max_duration_sec=MAX_AUDIO_DURATION
    )
    logger.info(f"PASCAL: {pascal_count} samples processed (with splitting)")

    # ------------------ YASEAN (WITH SUBFOLDER) ------------------
    logger.info("Processing YASEAN dataset...")
    yas = pd.read_excel(xls, "Yasean-HS")
    yasean_count = process_dataset_with_splitting(
        yas, YASEAN_DIR, "yasean", meta,
        file_col="Wav_file",
        folder_col="folder_name",
        max_duration_sec=MAX_AUDIO_DURATION
    )
    logger.info(f"YASEAN: {yasean_count} samples processed (with splitting)")

    # ------------------ SAVE JSON ------------------
    with open(META_OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    
    logger.info(f"Dataset built successfully with {len(meta)} total samples")
    logger.info(f"Meta file saved at: {META_OUT}")
    
    # Print class balance
    print_class_balance(meta, "OVERALL CLASS BALANCE")
    
    # Print source-label balance
    print_source_label_balance(meta, "SOURCE-LABEL CROSS-TABULATION")
    
    # Split dataset and save split mapping
    logger.info("Creating dataset splits (80% train, 10% val, 10% test)...")
    print("\n" + "="*60)
    print("Creating dataset split (80% train, 10% val, 10% test)...")
    print("Stratified by: label + dataset source for balanced distribution")
    print(f"Audio chunks: max {MAX_AUDIO_DURATION}s per file")
    split_data = split_dataset(meta, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)
    
    with open(SPLIT_OUT, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)
    
    logger.info(f"Dataset split saved at: {SPLIT_OUT}")
    print(f"\nDataset split saved at: {SPLIT_OUT}")
    print(f"\n{'Counts':^60}")
    print(f"  Train: {split_data['info']['train_count']:>4} samples ({split_data['info']['train_ratio']:.2%})")
    print(f"  Val:   {split_data['info']['val_count']:>4} samples ({split_data['info']['val_ratio']:.2%})")
    print(f"  Test:  {split_data['info']['test_count']:>4} samples ({split_data['info']['test_ratio']:.2%})")
    
    print(f"\n{'Source Distribution':^60}")
    print(f"{'Dataset':<12} {'Train':>12} {'Val':>12} {'Test':>12}")
    print("-" * 60)
    all_sources = set()
    for split_name in ["train", "val", "test"]:
        all_sources.update(split_data["source_distribution"][split_name].keys())
    
    for source in sorted(all_sources):
        train_count = split_data["source_distribution"]["train"].get(source, 0)
        val_count = split_data["source_distribution"]["val"].get(source, 0)
        test_count = split_data["source_distribution"]["test"].get(source, 0)
        print(f"{source:<12} {train_count:>12} {val_count:>12} {test_count:>12}")
    print("="*60 + "\n")

    return meta

# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Dataset Organization and Splitting Tool")
    logger.info("=" * 60)
    try:
        build_dataset()
        logger.info("=" * 60)
        logger.info("Dataset creation completed successfully!")
        logger.info("=" * 60)
    except Exception as e:
        logger.error(f"Error during dataset creation: {str(e)}", exc_info=True)
        raise

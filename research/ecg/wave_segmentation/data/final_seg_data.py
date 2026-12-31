#!/usr/bin/env python3
"""
ECG Segmentation Dataset Builder - Production Grade
=====================================================

Handles QTDB + LUDB with:
  ✓ Correct case-insensitive label mapping (no data loss)
  ✓ Data-level splits (train/val/test split at RECORD level, not window level)
  ✓ Robust error handling and diagnostics
  ✓ Comprehensive logging and progress tracking
  ✓ Quality metrics and validation
  ✓ No hardcoded versions - one unified pipeline

Author: Production Data Pipeline
Date: 2025
"""

from pathlib import Path
import os
import json
import glob
import random
import logging
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import wfdb
import webdataset as wds
from tqdm import tqdm
from scipy.signal import resample_poly

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = str(Path(__file__).resolve().parents[1])
QTDB_DIR = os.path.join(BASE_DIR, "dataset/qtdb")
LUDB_DIR = os.path.join(BASE_DIR, "dataset/ludb")
OUT_DIR = os.path.join(BASE_DIR, "dataset/ecg_segmentation_dataset_final")

TARGET_FS = 250
WINDOW_SEC = 6
WINDOW = TARGET_FS * WINDOW_SEC  # 1500 samples
STRIDE = WINDOW // 2  # 750 samples (50% overlap)

SHARD_SIZE = 1024
RANDOM_SEED = 42

# Data-level split (records are assigned to splits, not windows)
SPLIT_RATIO = {"train": 0.9, "val": 0.05, "test": 0.05}

# Labels
LABEL_BG, LABEL_P, LABEL_QRS, LABEL_T = 0, 1, 2, 3
LABEL_NAMES = {0: "BG", 1: "P", 2: "QRS", 3: "T"}

# LUDB lead to annotation extension mapping
# LEAD_TO_ANN = {
#     "I": "i", "II": "ii", "III": "iii",
#     "AVR": "avr", "AVL": "avl", "AVF": "avf",
#     "V1": "v1", "V2": "v2", "V3": "v3", "V4": "v4", "V5": "v5", "V6": "v6",
# }

LEAD_TO_ANN = {
    "II": "ii",
}

# Setup
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.makedirs(OUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("ECG_BUILDER")

# =========================================================
# DATA CLASSES
# =========================================================

@dataclass
class BuildStats:
    """Track statistics across pipeline"""
    dataset: str
    total_records: int = 0
    successful_records: int = 0
    failed_records: int = 0
    
    windows_created: int = 0
    windows_accepted: int = 0
    windows_rejected: int = 0
    
    total_qrs_samples: int = 0
    total_p_samples: int = 0
    total_t_samples: int = 0
    
    train_windows: int = 0
    val_windows: int = 0
    test_windows: int = 0
    
    def report(self):
        """Print statistics summary"""
        logger.info(f"\n{'='*80}")
        logger.info(f"{self.dataset} FINAL STATISTICS")
        logger.info(f"{'='*80}")
        logger.info(f"Records processed: {self.successful_records}/{self.total_records}")
        logger.info(f"Failed records: {self.failed_records}")
        logger.info(f"\nWindows:")
        logger.info(f"  Created: {self.windows_created}")
        logger.info(f"  Accepted: {self.windows_accepted}")
        logger.info(f"  Rejected: {self.windows_rejected}")
        logger.info(f"  Acceptance rate: {100*self.windows_accepted/max(1,self.windows_created):.1f}%")
        logger.info(f"\nAnnotation coverage:")
        logger.info(f"  QRS samples: {self.total_qrs_samples}")
        logger.info(f"  P samples: {self.total_p_samples}")
        logger.info(f"  T samples: {self.total_t_samples}")
        logger.info(f"  Total: {self.total_qrs_samples + self.total_p_samples + self.total_t_samples}")
        logger.info(f"\nData split:")
        logger.info(f"  Train: {self.train_windows} windows")
        logger.info(f"  Val: {self.val_windows} windows")
        logger.info(f"  Test: {self.test_windows} windows")
        logger.info(f"{'='*80}\n")

# =========================================================
# UTILITIES
# =========================================================

def resample(sig, fs):
    """Resample signal to TARGET_FS"""
    if fs == TARGET_FS:
        return sig
    return resample_poly(sig, TARGET_FS, fs)


def normalize(sig):
    """Normalize signal to zero mean, unit variance"""
    sig = np.nan_to_num(sig)
    mean = np.mean(sig)
    std = np.std(sig) + 1e-6
    return (sig - mean) / std


def choose_lead(record) -> Tuple[int, str]:
    """
    Choose best lead with preference order.
    Returns (index, lead_name_uppercase)
    """
    names = [s.upper() for s in record.sig_name]
    
    # Preference order for lead selection
    # for preferred in ["II", "I", "V2", "V3", "V4", "V5", "V1", "V6", "III", "AVR", "AVL", "AVF"]:
    for preferred in ["II"]:
        if preferred in names:
            return names.index(preferred), preferred
    
    # Fallback: first lead
    return 0, names[0] if names else "UNKNOWN"


def get_ludb_ann_ext(lead_name: str) -> Optional[str]:
    """Map lead name to LUDB annotation extension"""
    return LEAD_TO_ANN.get(lead_name.upper())


def split_records(records: List[str]) -> Dict[str, str]:
    """
    DATA-LEVEL SPLIT: Assign each record to train/val/test
    This ensures no data leakage between splits.
    """
    records = sorted(records)
    random.shuffle(records)
    
    n = len(records)
    train_count = int(n * SPLIT_RATIO["train"])
    val_count = int(n * SPLIT_RATIO["val"])
    
    split = {}
    for i, rec in enumerate(records):
        if i < train_count:
            split[rec] = "train"
        elif i < train_count + val_count:
            split[rec] = "val"
        else:
            split[rec] = "test"
    
    logger.info(f"Data split: train={train_count}, val={val_count}, test={n-train_count-val_count}")
    return split


# =========================================================
# LABEL MAPPING (CORRECT VERSION - HANDLES ALL CASES)
# =========================================================

def build_qtdb_mask(sig_len: int, ann, fs: float) -> np.ndarray:
    """
    QTDB: Beat-based annotations (point + symbol)
    Symbols: N/R/L/V (QRS), p (P wave), t (T wave)
    
    Mark ±12 samples around beat center for QRS,
    ±12 for P, ±20 for T
    """
    mask = np.zeros(sig_len, dtype=np.int8)
    if ann is None or len(ann.sample) == 0:
        return mask
    
    scale = TARGET_FS / fs
    
    for s, sym in zip(ann.sample, ann.symbol):
        idx = int(s * scale)
        
        if sym in ["N", "R", "L", "V"]:
            # QRS complex
            start = max(0, idx - 12)
            end = min(sig_len, idx + 12)
            
            # Cap width to reasonable size
            if (end - start) > 30:
                end = start + 30
            
            if (end - start) >= 6:
                mask[start:end] = LABEL_QRS
        
        elif sym == "p":
            # P wave
            mask[max(0, idx-12):min(sig_len, idx+12)] = LABEL_P
        
        elif sym == "t":
            # T wave
            mask[max(0, idx-20):min(sig_len, idx+20)] = LABEL_T
    
    return mask


def build_ludb_mask(sig_len: int, ann, fs: float) -> np.ndarray:
    """
    LUDB: Boundary-based annotations with onset/offset markers
    Format: '(' (onset) → wave_type (p/P/n/N/t/T) → ')' (offset)
    
    CRITICAL: This mapping handles BOTH uppercase and lowercase
    """
    mask = np.zeros(sig_len, dtype=np.int8)
    if ann is None or len(ann.sample) == 0:
        return mask
    
    scale = TARGET_FS / fs
    
    # CORRECT mapping: handles both upper and lowercase
    label_map = {
        "p": LABEL_P, "P": LABEL_P,        # P wave (both cases)
        "n": LABEL_QRS, "N": LABEL_QRS,    # QRS (both cases)
        "t": LABEL_T, "T": LABEL_T         # T wave (both cases)
    }
    
    # Parse triplets: (onset_marker, wave_type, offset_marker)
    i = 0
    while i < len(ann.symbol):
        if (i + 2 < len(ann.symbol) and 
            ann.symbol[i] == '(' and 
            ann.symbol[i + 2] == ')'):
            
            wave_type = ann.symbol[i + 1]  # DON'T force lowercase
            
            if wave_type in label_map:
                onset_idx = int(ann.sample[i] * scale)
                offset_idx = int(ann.sample[i + 2] * scale)
                
                # Clamp to signal bounds
                onset_idx = max(0, min(sig_len - 1, onset_idx))
                offset_idx = max(0, min(sig_len - 1, offset_idx))
                
                # Ensure valid region (at least 3 samples)
                if offset_idx > onset_idx and (offset_idx - onset_idx) >= 3:
                    label = label_map[wave_type]
                    mask[onset_idx:offset_idx+1] = label
            
            i += 3
        else:
            i += 1
    
    return mask


# =========================================================
# WINDOW VALIDATION
# =========================================================

def clean_qrs_segments(mask: np.ndarray) -> np.ndarray:
    """Remove fragmented QRS segments < 6 samples"""
    qrs_idx = np.where(mask == LABEL_QRS)[0]
    
    if len(qrs_idx) == 0:
        return mask
    
    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
    
    for seg in segments:
        if len(seg) < 6:
            mask[seg] = LABEL_BG
    
    return mask


def validate_window(mask: np.ndarray) -> bool:
    """
    Validate window for physiological consistency.
    
    Rules:
    - Pure background is valid (allow negatives)
    - If QRS present: check for fragmentation + RR consistency
    """
    qrs_idx = np.where(mask == LABEL_QRS)[0]
    
    # Pure background is valid
    if len(qrs_idx) == 0:
        return True
    
    # Check for fragmentation
    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
    
    # Minimum physiological width (5 samples @ 250 Hz = 20 ms)
    for seg in segments:
        if len(seg) < 5:
            return False
    
    # RR interval consistency (if multiple QRS complexes)
    if len(segments) > 1:
        centers = np.array([int(np.mean(seg)) for seg in segments])
        rr = np.diff(centers)
        
        # Reject only extreme cases (RR < 8 samples = 32 ms = physiologically impossible)
        # This is lenient enough for ectopic beats and irregular rhythms
        if np.min(rr) < 8:
            return False
    
    return True


def build_windows(sig: np.ndarray, mask: np.ndarray):
    """Generate overlapping windows with 50% stride"""
    for i in range(0, len(sig) - WINDOW + 1, STRIDE):
        yield sig[i:i+WINDOW], mask[i:i+WINDOW], i


# =========================================================
# WRITER
# =========================================================

class Writer:
    """WebDataset writer for each split"""
    
    def __init__(self, split: str):
        pattern = os.path.join(OUT_DIR, f"{split}-%06d.tar")
        self.writer = wds.ShardWriter(f"file:{pattern}", maxcount=SHARD_SIZE)
        self.count = 0
    
    def write(self, sample: dict) -> None:
        """Write sample to dataset"""
        self.writer.write(sample)
        self.count += 1
    
    def close(self) -> None:
        """Flush and close writer"""
        self.writer.close()


# =========================================================
# PROCESS QTDB
# =========================================================

def process_qtdb(records: List[str], split_map: Dict[str, str], writers: Dict[str, Writer]):
    """
    Process QTDB records with beat-based annotations
    
    QTDB format:
      - Point annotations with beat markers
      - Lead-independent annotations
      - Symbols: N/R/L/V (QRS), p (P), t (T)
    """
    stats = BuildStats("QTDB", total_records=len(records))
    
    for rec in tqdm(records, desc="QTDB Processing", unit="record"):
        try:
            record = wfdb.rdrecord(rec)
            ann = None
            
            # Try multiple annotation types
            for ann_type in ["pu", "q1c", "qt1", "q2c", "qt2"]:
                try:
                    ann = wfdb.rdann(rec, ann_type)
                    break
                except:
                    continue
            
            if ann is None:
                logger.debug(f"QTDB {os.path.basename(rec)}: No annotations found")
                stats.failed_records += 1
                continue
            
            # Select lead
            lead_idx, lead_name = choose_lead(record)
            sig = record.p_signal[:, lead_idx]
            
            # Preprocess
            sig = normalize(resample(sig, record.fs))
            mask = build_qtdb_mask(len(sig), ann, record.fs)
            
            # Skip if no annotations
            if np.sum(mask) == 0:
                stats.failed_records += 1
                continue
            
            # Process windows
            split = split_map[rec]
            window_count = 0
            
            for i, (x, m, start) in enumerate(build_windows(sig, mask)):
                # Clean and validate
                m = clean_qrs_segments(m)
                
                # Cap oversized QRS segments
                qrs_idx = np.where(m == LABEL_QRS)[0]
                if len(qrs_idx) > 0:
                    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
                    for seg in segments:
                        if len(seg) > 35:
                            mid = seg[len(seg) // 2]
                            m[seg] = LABEL_BG
                            m[mid-15:mid+15] = LABEL_QRS
                
                if not validate_window(m):
                    stats.windows_rejected += 1
                    continue
                
                # Balance: skip very sparse QRS windows (optional)
                qrs_ratio = np.mean(m == LABEL_QRS)
                if qrs_ratio < 0.03 and random.random() > 0.2:
                    stats.windows_rejected += 1
                    continue
                
                # Write sample
                key = f"qtdb_{os.path.basename(rec)}_{i:06d}"
                writers[split].write({
                    "__key__": key,
                    "ecg.npy": x.astype(np.float32),
                    "mask.npy": m.astype(np.int8),
                    "meta.json": json.dumps({
                        "dataset": "qtdb",
                        "lead": lead_name,
                        "record": os.path.basename(rec)
                    })
                })
                
                # Track stats
                stats.windows_created += 1
                stats.windows_accepted += 1
                stats.total_qrs_samples += np.sum(m == LABEL_QRS)
                stats.total_p_samples += np.sum(m == LABEL_P)
                stats.total_t_samples += np.sum(m == LABEL_T)
                
                if split == "train":
                    stats.train_windows += 1
                elif split == "val":
                    stats.val_windows += 1
                else:
                    stats.test_windows += 1
                
                window_count += 1
            
            if window_count > 0:
                stats.successful_records += 1
            else:
                stats.failed_records += 1
        
        except Exception as e:
            logger.debug(f"QTDB {os.path.basename(rec)}: {e}")
            stats.failed_records += 1
    
    stats.report()
    return stats


# =========================================================
# PROCESS LUDB
# =========================================================

def process_ludb(records: List[str], split_map: Dict[str, str], writers: Dict[str, Writer]):
    """
    Process LUDB records with boundary-based annotations
    
    LUDB format:
      - Lead-specific annotations
      - Boundary markers: ( ) with wave type in between
      - Symbols: p/P (P wave), n/N (QRS), t/T (T wave)
    """
    stats = BuildStats("LUDB", total_records=len(records))
    
    for rec in tqdm(records, desc="LUDB Processing", unit="record"):
        try:
            record = wfdb.rdrecord(rec)
            
            # Select lead
            lead_idx, lead_name = choose_lead(record)
            ann_ext = get_ludb_ann_ext(lead_name)
            
            if ann_ext is None:
                logger.debug(f"LUDB {os.path.basename(rec)}: No mapping for lead {lead_name}")
                stats.failed_records += 1
                continue
            
            # Load annotations
            try:
                ann = wfdb.rdann(rec, ann_ext)
            except Exception as e:
                logger.debug(f"LUDB {os.path.basename(rec)}.{ann_ext}: {e}")
                stats.failed_records += 1
                continue
            
            # Preprocess
            sig = record.p_signal[:, lead_idx]
            sig = normalize(resample(sig, record.fs))
            mask = build_ludb_mask(len(sig), ann, record.fs)
            
            # Skip if no annotations
            if np.sum(mask) == 0:
                logger.debug(f"LUDB {os.path.basename(rec)}.{ann_ext}: Empty mask")
                stats.failed_records += 1
                continue
            
            # Process windows
            split = split_map[rec]
            window_count = 0
            
            for i, (x, m, start) in enumerate(build_windows(sig, mask)):
                # Clean and validate
                m = clean_qrs_segments(m)
                
                # Cap oversized QRS segments
                qrs_idx = np.where(m == LABEL_QRS)[0]
                if len(qrs_idx) > 0:
                    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
                    for seg in segments:
                        if len(seg) > 35:
                            mid = seg[len(seg) // 2]
                            m[seg] = LABEL_BG
                            m[mid-15:mid+15] = LABEL_QRS
                
                if not validate_window(m):
                    stats.windows_rejected += 1
                    continue
                
                # Require minimum annotation (valid across all window types)
                ann_sum = np.sum(m)
                if ann_sum < 10:
                    stats.windows_rejected += 1
                    continue
                
                # Write sample
                key = f"ludb_{os.path.basename(rec)}_{i:06d}"
                writers[split].write({
                    "__key__": key,
                    "ecg.npy": x.astype(np.float32),
                    "mask.npy": m.astype(np.int8),
                    "meta.json": json.dumps({
                        "dataset": "ludb",
                        "lead": lead_name,
                        "record": os.path.basename(rec)
                    })
                })
                
                # Track stats
                stats.windows_created += 1
                stats.windows_accepted += 1
                stats.total_qrs_samples += np.sum(m == LABEL_QRS)
                stats.total_p_samples += np.sum(m == LABEL_P)
                stats.total_t_samples += np.sum(m == LABEL_T)
                
                if split == "train":
                    stats.train_windows += 1
                elif split == "val":
                    stats.val_windows += 1
                else:
                    stats.test_windows += 1
                
                window_count += 1
            
            if window_count > 0:
                stats.successful_records += 1
            else:
                stats.failed_records += 1
        
        except Exception as e:
            logger.debug(f"LUDB {os.path.basename(rec)}: {e}")
            stats.failed_records += 1
    
    stats.report()
    return stats


# =========================================================
# MAIN
# =========================================================

def find_records(root: str) -> List[str]:
    """Find all .hea files and return base paths"""
    return [f[:-4] for f in glob.glob(os.path.join(root, "**/*.hea"), recursive=True)]


def main():
    logger.info(f"\n{'='*80}")
    logger.info("ECG SEGMENTATION DATASET BUILDER - PRODUCTION GRADE")
    logger.info(f"{'='*80}\n")
    
    # Find records
    qtdb_records = find_records(QTDB_DIR)
    ludb_records = find_records(LUDB_DIR)
    
    logger.info(f"Found {len(qtdb_records)} QTDB records")
    logger.info(f"Found {len(ludb_records)} LUDB records")
    logger.info(f"Output directory: {OUT_DIR}\n")
    
    # Data-level splits
    qtdb_split = split_records(qtdb_records)
    ludb_split = split_records(ludb_records)
    
    # Initialize writers
    writers = {
        "train": Writer("train"),
        "val": Writer("val"),
        "test": Writer("test")
    }
    
    logger.info(f"\nProcessing datasets...\n")
    
    # Process both datasets
    qtdb_stats = process_qtdb(qtdb_records, qtdb_split, writers)
    ludb_stats = process_ludb(ludb_records, ludb_split, writers)
    
    # Close writers
    for w in writers.values():
        w.close()
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("COMBINED DATASET SUMMARY")
    logger.info(f"{'='*80}")
    logger.info(f"Total windows: {qtdb_stats.windows_accepted + ludb_stats.windows_accepted}")
    logger.info(f"  QTDB: {qtdb_stats.windows_accepted}")
    logger.info(f"  LUDB: {ludb_stats.windows_accepted}")
    logger.info(f"\nTrain: {qtdb_stats.train_windows + ludb_stats.train_windows}")
    logger.info(f"Val: {qtdb_stats.val_windows + ludb_stats.val_windows}")
    logger.info(f"Test: {qtdb_stats.test_windows + ludb_stats.test_windows}")
    logger.info(f"\nAnnotation totals:")
    logger.info(f"  QRS: {qtdb_stats.total_qrs_samples + ludb_stats.total_qrs_samples}")
    logger.info(f"  P: {qtdb_stats.total_p_samples + ludb_stats.total_p_samples}")
    logger.info(f"  T: {qtdb_stats.total_t_samples + ludb_stats.total_t_samples}")
    logger.info(f"\n{'='*80}")
    logger.info("DATASET BUILD COMPLETE")
    logger.info(f"{'='*80}\n")


if __name__ == "__main__":
    main()

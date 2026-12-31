#!/usr/bin/env python3
"""
ECG Dataset Inspection & Validation Script
============================================
Diagnose where data is being loaded, transformed, and rejected.
Tracks every annotation from raw load → window creation → validation.
"""

from pathlib import Path
import os
import json
import glob
import random
import logging
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import numpy as np
import wfdb
from scipy.signal import resample_poly

# =========================================================
# CONFIG
# =========================================================

BASE_DIR = str(Path(__file__).resolve().parents[1])
QTDB_DIR = os.path.join(BASE_DIR, "dataset/qtdb")
LUDB_DIR = os.path.join(BASE_DIR, "dataset/ludb")

TARGET_FS = 250
WINDOW_SEC = 6
WINDOW = TARGET_FS * WINDOW_SEC
STRIDE = WINDOW // 2

LABEL_BG, LABEL_P, LABEL_QRS, LABEL_T = 0, 1, 2, 3
LABEL_NAMES = {0: "BG", 1: "P", 2: "QRS", 3: "T"}

# LUDB lead mapping
LEAD_TO_ANN = {
    "I": "i", "II": "ii", "III": "iii",
    "AVR": "avr", "AVL": "avl", "AVF": "avf",
    "V1": "v1", "V2": "v2", "V3": "v3", "V4": "v4", "V5": "v5", "V6": "v6",
}

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger("INSPECTOR")

# =========================================================
# UTILS
# =========================================================

def resample(sig, fs):
    if fs == TARGET_FS:
        return sig
    return resample_poly(sig, TARGET_FS, fs)


def normalize(sig):
    sig = np.nan_to_num(sig)
    return (sig - np.mean(sig)) / (np.std(sig) + 1e-6)


def build_windows(sig, mask):
    """Yield (signal, mask, start_idx)"""
    for i in range(0, len(sig) - WINDOW + 1, STRIDE):
        yield sig[i:i+WINDOW], mask[i:i+WINDOW], i


def get_ludb_annotation_ext(lead_name: str) -> Optional[str]:
    """Map lead name to LUDB annotation file extension"""
    lead_upper = lead_name.upper()
    return LEAD_TO_ANN.get(lead_upper, None)


def choose_lead_index(record) -> Tuple[int, str]:
    """Choose best lead and return (index, lead_name_uppercase)"""
    names = [s.upper() for s in record.sig_name]
    
    for p in ["II", "I", "V2", "V3", "V4", "V5", "V1", "V6", "III", "AVR", "AVL", "AVF"]:
        if p in names:
            idx = names.index(p)
            return idx, p
    
    return 0, names[0] if names else "UNKNOWN"


# =========================================================
# ANNOTATION ANALYSIS
# =========================================================

class AnnotationAnalyzer:
    """Analyze raw annotation files before any processing"""
    
    def __init__(self):
        self.stats = {
            "total_records": 0,
            "records_with_ann": 0,
            "total_annotations": 0,
            "symbol_distribution": defaultdict(int),
            "case_analysis": {"upper": 0, "lower": 0, "special": 0, "mixed": 0},
            "examples": []
        }
    
    def analyze_qtdb(self, records: List[str]):
        """Analyze QTDB annotation patterns"""
        print("\n" + "="*80)
        print("QTDB ANNOTATION ANALYSIS")
        print("="*80)
        
        for rec in records[:5]:  # Sample first 5
            try:
                record = wfdb.rdrecord(rec)
                ann = None
                
                for name in ["pu", "q1c", "qt1"]:
                    try:
                        ann = wfdb.rdann(rec, name)
                        ann_type = name
                        break
                    except:
                        continue
                
                if ann is None:
                    print(f"\n{os.path.basename(rec)}: NO ANNOTATIONS FOUND")
                    continue
                
                self.stats["records_with_ann"] += 1
                self.stats["total_annotations"] += len(ann.sample)
                
                # Count symbols
                for sym in ann.symbol:
                    self.stats["symbol_distribution"][sym] += 1
                
                print(f"\n{os.path.basename(rec)}:")
                print(f"  Annotation type: {ann_type}")
                print(f"  Total samples: {len(ann.sample)}")
                print(f"  Lead: {record.sig_name} @ {record.fs} Hz")
                print(f"  Symbols found: {set(ann.symbol)}")
                print(f"  Sample range: {min(ann.sample)} - {max(ann.sample)}")
                print(f"\n  First 15 annotations:")
                for i, (s, sym) in enumerate(zip(ann.sample[:15], ann.symbol[:15])):
                    print(f"    {i:2d}: sample={s:5d} | symbol='{sym}'")
                
            except Exception as e:
                print(f"\n{os.path.basename(rec)}: ERROR - {e}")
        
        print(f"\nQTDB Summary:")
        print(f"  Symbol distribution: {dict(self.stats['symbol_distribution'])}")
    
    def analyze_ludb(self, records: List[str]):
        """Analyze LUDB annotation patterns"""
        print("\n" + "="*80)
        print("LUDB ANNOTATION ANALYSIS")
        print("="*80)
        
        case_dist = {"upper": 0, "lower": 0, "special": 0}
        all_symbols = set()
        
        for rec in records[:5]:  # Sample first 5
            try:
                record = wfdb.rdrecord(rec)
                lead_idx, lead_name = choose_lead_index(record)
                ann_ext = get_ludb_annotation_ext(lead_name)
                
                if ann_ext is None:
                    print(f"\n{os.path.basename(rec)}: NO ANNOTATION MAPPING for lead {lead_name}")
                    continue
                
                try:
                    ann = wfdb.rdann(rec, ann_ext)
                except Exception as e:
                    print(f"\n{os.path.basename(rec)}.{ann_ext}: LOAD FAILED - {e}")
                    continue
                
                self.stats["records_with_ann"] += 1
                self.stats["total_annotations"] += len(ann.sample)
                
                # Analyze case
                for sym in ann.symbol:
                    all_symbols.add(sym)
                    if sym.isupper():
                        case_dist["upper"] += 1
                    elif sym.islower():
                        case_dist["lower"] += 1
                    else:
                        case_dist["special"] += 1
                
                print(f"\n{os.path.basename(rec)}:")
                print(f"  Selected lead: {lead_name} (ext: .{ann_ext})")
                print(f"  Total annotations: {len(ann.sample)}")
                print(f"  Signal length: {len(record.p_signal)} @ {record.fs} Hz")
                print(f"  Unique symbols: {set(ann.symbol)}")
                print(f"  Case distribution: upper={sum(1 for s in ann.symbol if s.isupper())}, "
                      f"lower={sum(1 for s in ann.symbol if s.islower())}, "
                      f"special={sum(1 for s in ann.symbol if not s.isalpha())}")
                
                print(f"\n  First 30 annotations (sample, symbol):")
                for i, (s, sym) in enumerate(zip(ann.sample[:30], ann.symbol[:30])):
                    print(f"    {i:2d}: sample={s:5d} | symbol='{sym}'")
                
            except Exception as e:
                print(f"\n{os.path.basename(rec)}: ERROR - {e}")
        
        print(f"\nLUDB Summary:")
        print(f"  All unique symbols found: {all_symbols}")
        print(f"  Case distribution: {case_dist}")


# =========================================================
# LABEL MAPPING VALIDATION
# =========================================================

class LabelMappingValidator:
    """Test different label mapping approaches"""
    
    @staticmethod
    def build_ludb_mask_v1(sig_len, ann, fs):
        """V1 approach: case-insensitive"""
        mask = np.zeros(sig_len, dtype=np.int8)
        if ann is None or len(ann.sample) == 0:
            return mask
        
        scale = TARGET_FS / fs
        label_map = {
            "p": LABEL_P, "P": LABEL_P,
            "N": LABEL_QRS, "n": LABEL_QRS,
            "t": LABEL_T, "T": LABEL_T
        }
        
        i = 0
        while i < len(ann.symbol):
            if (i + 2 < len(ann.symbol) and 
                ann.symbol[i] == '(' and 
                ann.symbol[i + 2] == ')'):
                
                wave_type = ann.symbol[i + 1]
                
                if wave_type in label_map:
                    onset_idx = int(ann.sample[i] * scale)
                    offset_idx = int(ann.sample[i + 2] * scale)
                    
                    onset_idx = max(0, min(sig_len - 1, onset_idx))
                    offset_idx = max(0, min(sig_len - 1, offset_idx))
                    
                    if offset_idx > onset_idx and (offset_idx - onset_idx) >= 3:
                        label = label_map[wave_type]
                        mask[onset_idx:offset_idx+1] = label
                
                i += 3
            else:
                i += 1
        
        return mask
    
    @staticmethod
    def build_ludb_mask_v2(sig_len, ann, fs):
        """V2 approach: case-sensitive (only lowercase)"""
        mask = np.zeros(sig_len, dtype=np.int8)
        if ann is None or len(ann.sample) == 0:
            return mask
        
        scale = TARGET_FS / fs
        label_map = {
            "p": LABEL_P, "P": LABEL_P,        # Both cases
            "N": LABEL_QRS, "n": LABEL_QRS,    # ← Include lowercase
            "t": LABEL_T, "T": LABEL_T         # Both cases
        }
        
        i = 0
        while i < len(ann.symbol):
            if (i + 2 < len(ann.symbol) and 
                ann.symbol[i] == '(' and 
                ann.symbol[i + 2] == ')'):
                
                wave_type = ann.symbol[i + 1]
                
                if wave_type in label_map:
                    onset_idx = int(ann.sample[i] * scale)
                    offset_idx = int(ann.sample[i + 2] * scale)
                    
                    onset_idx = max(0, min(sig_len - 1, onset_idx))
                    offset_idx = max(0, min(sig_len - 1, offset_idx))
                    
                    if offset_idx > onset_idx and (offset_idx - onset_idx) >= 3:
                        label = label_map[wave_type]
                        mask[onset_idx:offset_idx+1] = label
                
                i += 3
            else:
                i += 1
        
        return mask
    
    @staticmethod
    def compare_masks(mask_v1, mask_v2, record_name):
        """Compare two mask outputs"""
        diff = mask_v1 != mask_v2
        
        if not np.any(diff):
            return "IDENTICAL"
        
        # Where they differ, what changed?
        changes = {}
        for v1_label in range(4):
            for v2_label in range(4):
                if v1_label == v2_label:
                    continue
                changed = np.sum((mask_v1 == v1_label) & (mask_v2 == v2_label))
                if changed > 0:
                    changes[f"{LABEL_NAMES[v1_label]} → {LABEL_NAMES[v2_label]}"] = changed
        
        return changes
    
    @staticmethod
    def analyze_ludb_mapping(records: List[str]):
        """Compare label mapping approaches on sample records"""
        print("\n" + "="*80)
        print("LUDB LABEL MAPPING COMPARISON (V1 vs V2)")
        print("="*80)
        
        for rec in records[:3]:
            try:
                record = wfdb.rdrecord(rec)
                lead_idx, lead_name = choose_lead_index(record)
                ann_ext = get_ludb_annotation_ext(lead_name)
                
                if ann_ext is None:
                    print(f"\n{os.path.basename(rec)}: SKIP (no mapping)")
                    continue
                
                try:
                    ann = wfdb.rdann(rec, ann_ext)
                except Exception as e:
                    print(f"\n{os.path.basename(rec)}: SKIP (ann load failed)")
                    continue
                
                sig = record.p_signal[:, lead_idx]
                sig = normalize(resample(sig, record.fs))
                
                mask_v1 = LabelMappingValidator.build_ludb_mask_v1(len(sig), ann, record.fs)
                mask_v2 = LabelMappingValidator.build_ludb_mask_v2(len(sig), ann, record.fs)
                
                diff = LabelMappingValidator.compare_masks(mask_v1, mask_v2, os.path.basename(rec))
                
                print(f"\n{os.path.basename(rec)} (lead {lead_name}):")
                print(f"  V1 mask sum: {np.sum(mask_v1)} samples")
                print(f"  V2 mask sum: {np.sum(mask_v2)} samples")
                
                if diff == "IDENTICAL":
                    print(f"  RESULT: {diff}")
                else:
                    print(f"  DIFFERENCES:")
                    for change, count in diff.items():
                        print(f"    {change}: {count} samples")
                
                # Sample annotation symbols
                print(f"  Symbols in record: {set(ann.symbol)}")
                
            except Exception as e:
                print(f"\n{os.path.basename(rec)}: ERROR - {e}")


# =========================================================
# WINDOW VALIDATION ANALYSIS
# =========================================================

class WindowValidationAnalyzer:
    """Trace window creation and rejection"""
    
    def __init__(self):
        self.stats = {
            "total_windows_created": 0,
            "rejected_validation": 0,
            "rejected_min_ann": 0,
            "accepted": 0,
            "window_types": defaultdict(int),
            "rejected_types": defaultdict(int),
            "qrs_segment_widths": [],
            "rr_intervals": [],
        }
    
    def clean_qrs_segments(self, mask):
        """Remove fragmented QRS segments < 6 samples"""
        qrs_idx = np.where(mask == LABEL_QRS)[0]
        
        if len(qrs_idx) == 0:
            return mask
        
        segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
        
        for seg in segments:
            if len(seg) < 6:
                mask[seg] = LABEL_BG
        
        return mask
    
    def validate_window_v1(self, mask):
        """V1: Basic validation - just check QRS fragmentation"""
        qrs_idx = np.where(mask == LABEL_QRS)[0]
        
        if len(qrs_idx) == 0:
            return True  # Allow negatives
        
        segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
        
        for seg in segments:
            if len(seg) < 6:
                return False
        
        return True
    
    def validate_window_v2(self, mask):
        """V2: Strict validation - QRS fragmentation + RR consistency"""
        qrs_idx = np.where(mask == LABEL_QRS)[0]
        
        if len(qrs_idx) == 0:
            return True  # Pure background is valid
        
        segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
        
        for seg in segments:
            if len(seg) < 5:
                return False
        
        if len(segments) > 1:
            centers = np.array([int(np.mean(seg)) for seg in segments])
            rr = np.diff(centers)
            
            if np.min(rr) < 10:
                return False
        
        return True
    
    def analyze_window(self, x, m, window_idx, record_name, dataset):
        """Detailed analysis of a single window"""
        # Post-clean
        m_clean = self.clean_qrs_segments(m.copy())
        
        # Cap oversized
        qrs_idx = np.where(m_clean == LABEL_QRS)[0]
        if len(qrs_idx) > 0:
            segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
            for seg in segments:
                if len(seg) > 35:
                    mid = seg[len(seg) // 2]
                    m_clean[seg] = LABEL_BG
                    m_clean[mid-15:mid+15] = LABEL_QRS
        
        # Classify
        qrs_count = np.sum(m_clean == LABEL_QRS)
        p_count = np.sum(m_clean == LABEL_P)
        t_count = np.sum(m_clean == LABEL_T)
        total_ann = qrs_count + p_count + t_count
        
        if qrs_count > 0:
            window_type = "QRS"
        elif p_count > 0 or t_count > 0:
            if p_count > 0 and t_count > 0:
                window_type = "P+T"
            elif p_count > 0:
                window_type = "P_only"
            else:
                window_type = "T_only"
        else:
            window_type = "BG"
        
        self.stats["total_windows_created"] += 1
        self.stats["window_types"][window_type] += 1
        
        # Validation checks
        val_v1 = self.validate_window_v1(m_clean)
        val_v2 = self.validate_window_v2(m_clean)
        
        # Min annotation check
        min_ann_pass = total_ann >= 10
        
        # Record QRS stats
        if qrs_count > 0:
            qrs_idx = np.where(m_clean == LABEL_QRS)[0]
            segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
            for seg in segments:
                self.stats["qrs_segment_widths"].append(len(seg))
            
            if len(segments) > 1:
                centers = np.array([int(np.mean(seg)) for seg in segments])
                rr = np.diff(centers)
                for r in rr:
                    self.stats["rr_intervals"].append(r)
        
        return {
            "window_type": window_type,
            "qrs": qrs_count,
            "p": p_count,
            "t": t_count,
            "total": total_ann,
            "val_v1": val_v1,
            "val_v2": val_v2,
            "min_ann": min_ann_pass,
            "would_accept_v1": val_v1 and (total_ann >= 10 or window_type == "BG"),
            "would_accept_v2": val_v2 and (total_ann >= 10 or window_type == "BG"),
        }
    
    def analyze_ludb_windows(self, records: List[str]):
        """Analyze window creation/rejection on LUDB records"""
        print("\n" + "="*80)
        print("LUDB WINDOW VALIDATION ANALYSIS")
        print("="*80)
        
        acceptance_diff = 0
        examples = []
        
        for rec in records[:3]:
            try:
                record = wfdb.rdrecord(rec)
                lead_idx, lead_name = choose_lead_index(record)
                ann_ext = get_ludb_annotation_ext(lead_name)
                
                if ann_ext is None:
                    continue
                
                try:
                    ann = wfdb.rdann(rec, ann_ext)
                except:
                    continue
                
                sig = record.p_signal[:, lead_idx]
                sig = normalize(resample(sig, record.fs))
                mask = LabelMappingValidator.build_ludb_mask_v1(len(sig), ann, record.fs)
                
                if np.sum(mask) == 0:
                    continue
                
                print(f"\n{os.path.basename(rec)} (lead {lead_name}):")
                print(f"  Total windows possible: {len(sig) // STRIDE}")
                
                window_results = []
                for i, (x, m, start) in enumerate(build_windows(sig, mask)):
                    result = self.analyze_window(x, m, i, os.path.basename(rec), "ludb")
                    window_results.append(result)
                    
                    # Track divergence
                    if result["would_accept_v1"] != result["would_accept_v2"]:
                        acceptance_diff += 1
                        examples.append({
                            "record": rec,
                            "window": i,
                            "type": result["window_type"],
                            "result": result
                        })
                
                # Summary for this record
                v1_accepts = sum(1 for r in window_results if r["would_accept_v1"])
                v2_accepts = sum(1 for r in window_results if r["would_accept_v2"])
                
                print(f"  V1 would accept: {v1_accepts}/{len(window_results)}")
                print(f"  V2 would accept: {v2_accepts}/{len(window_results)}")
                print(f"  Difference: {abs(v1_accepts - v2_accepts)}")
                
                # Show window distribution
                type_dist = defaultdict(int)
                for r in window_results:
                    type_dist[r["window_type"]] += 1
                print(f"  Window types: {dict(type_dist)}")
                
            except Exception as e:
                logger.debug(f"Window analysis failed for {rec}: {e}")
        
        # Show divergence examples
        if examples:
            print(f"\n{len(examples)} windows with divergent acceptance:")
            for ex in examples[:5]:
                r = ex["result"]
                print(f"  {os.path.basename(ex['record'])}.{ex['window']}: "
                      f"type={r['window_type']}, qrs={r['qrs']}, p={r['p']}, t={r['t']}")
                if not r["val_v1"]:
                    print(f"    → V1 rejects (val)")
                if not r["val_v2"]:
                    print(f"    → V2 rejects (val)")
                if not r["min_ann"]:
                    print(f"    → Both reject (min_ann={r['total']} < 10)")


# =========================================================
# DATA FLOW SUMMARY
# =========================================================

class DataFlowTracer:
    """End-to-end tracking of data through pipeline"""
    
    @staticmethod
    def trace_ludb_record(rec_path):
        """Complete trace of one record through both pipelines"""
        print("\n" + "="*80)
        print(f"COMPLETE DATA FLOW: {os.path.basename(rec_path)}")
        print("="*80)
        
        try:
            record = wfdb.rdrecord(rec_path)
            lead_idx, lead_name = choose_lead_index(record)
            ann_ext = get_ludb_annotation_ext(lead_name)
            
            print(f"\n1. LOAD STAGE")
            print(f"   Record: {record.sig_name} @ {record.fs} Hz")
            print(f"   Signal length: {len(record.p_signal)} samples")
            print(f"   Selected lead: {lead_name} (index {lead_idx})")
            print(f"   Annotation file: .{ann_ext}")
            
            try:
                ann = wfdb.rdann(rec_path, ann_ext)
            except Exception as e:
                print(f"   ❌ ANNOTATION LOAD FAILED: {e}")
                return
            
            print(f"   Annotations loaded: {len(ann.sample)} samples")
            print(f"   Unique symbols: {set(ann.symbol)}")
            
            sig = record.p_signal[:, lead_idx]
            sig = normalize(resample(sig, record.fs))
            
            print(f"\n2. PREPROCESSING")
            print(f"   Resampled to: {TARGET_FS} Hz")
            print(f"   Signal length post-resample: {len(sig)} samples")
            print(f"   Signal range: [{sig.min():.3f}, {sig.max():.3f}]")
            
            # Mask building
            mask_v1 = LabelMappingValidator.build_ludb_mask_v1(len(sig), ann, record.fs)
            mask_v2 = LabelMappingValidator.build_ludb_mask_v2(len(sig), ann, record.fs)
            
            print(f"\n3. ANNOTATION MAPPING")
            print(f"   V1 mask (case-insensitive):")
            print(f"      QRS: {np.sum(mask_v1 == LABEL_QRS)} samples")
            print(f"      P:   {np.sum(mask_v1 == LABEL_P)} samples")
            print(f"      T:   {np.sum(mask_v1 == LABEL_T)} samples")
            print(f"      Total: {np.sum(mask_v1)} samples")
            
            print(f"   V2 mask (case-sensitive):")
            print(f"      QRS: {np.sum(mask_v2 == LABEL_QRS)} samples")
            print(f"      P:   {np.sum(mask_v2 == LABEL_P)} samples")
            print(f"      T:   {np.sum(mask_v2 == LABEL_T)} samples")
            print(f"      Total: {np.sum(mask_v2)} samples")
            
            if np.sum(mask_v1) == 0:
                print(f"   ⚠️  V1 mask is EMPTY - no windows will be created")
                return
            if np.sum(mask_v2) == 0:
                print(f"   ⚠️  V2 mask is EMPTY - no windows will be created")
                return
            
            # Window creation
            print(f"\n4. WINDOW CREATION")
            print(f"   Window size: {WINDOW} samples ({WINDOW_SEC} sec @ {TARGET_FS} Hz)")
            print(f"   Stride: {STRIDE} samples")
            total_possible = len(sig) // STRIDE
            print(f"   Total possible windows: {total_possible}")
            
            analyzer = WindowValidationAnalyzer()
            
            v1_accept = 0
            v2_accept = 0
            window_data = []
            
            for i, (x, m, start) in enumerate(build_windows(sig, mask_v1)):
                result = analyzer.analyze_window(x, m, i, os.path.basename(rec_path), "ludb")
                window_data.append(result)
                
                if result["would_accept_v1"]:
                    v1_accept += 1
                if result["would_accept_v2"]:
                    v2_accept += 1
            
            print(f"   Windows created from V1 mask: {len(window_data)}")
            print(f"   Windows created from V2 mask: {len(window_data)} (same data)")
            
            # Validation summary
            print(f"\n5. VALIDATION & ACCEPTANCE")
            print(f"   V1 pipeline: {v1_accept}/{len(window_data)} windows accepted")
            print(f"   V2 pipeline: {v2_accept}/{len(window_data)} windows accepted")
            print(f"   Difference: {abs(v1_accept - v2_accept)} windows")
            
            # Distribution
            type_dist = defaultdict(int)
            for w in window_data:
                type_dist[w["window_type"]] += 1
            
            print(f"\n   Window type distribution:")
            for wtype, count in sorted(type_dist.items()):
                print(f"      {wtype}: {count}")
            
            # Show rejection patterns
            v1_val_rejects = sum(1 for w in window_data if not w["val_v1"])
            v2_val_rejects = sum(1 for w in window_data if not w["val_v2"])
            min_ann_rejects = sum(1 for w in window_data if not w["min_ann"])
            
            print(f"\n   Rejection breakdown:")
            print(f"      V1 validation rejects: {v1_val_rejects}")
            print(f"      V2 validation rejects: {v2_val_rejects} (extra: {v2_val_rejects - v1_val_rejects})")
            print(f"      Min annotation rejects: {min_ann_rejects}")
            
            # Show examples of rejected windows
            print(f"\n   Examples of rejected windows (V2 only):")
            count = 0
            for i, w in enumerate(window_data):
                if w["would_accept_v1"] and not w["would_accept_v2"]:
                    reason = "validation" if not w["val_v2"] else "other"
                    print(f"      Window {i}: type={w['window_type']}, "
                          f"qrs={w['qrs']}, p={w['p']}, t={w['t']}, reason={reason}")
                    count += 1
                    if count >= 5:
                        break
            
        except Exception as e:
            print(f"ERROR: {e}")


# =========================================================
# MAIN INSPECTION
# =========================================================

def find_records(root):
    """Find all .hea files and return base names"""
    return [f[:-4] for f in glob.glob(os.path.join(root, "**/*.hea"), recursive=True)]


def main():
    print("\n" + "="*80)
    print("ECG DATASET INSPECTION SUITE")
    print("="*80)
    
    # Find records
    qtdb = find_records(QTDB_DIR)
    ludb = find_records(LUDB_DIR)
    
    print(f"\nDatasets found:")
    print(f"  QTDB: {len(qtdb)} records")
    print(f"  LUDB: {len(ludb)} records")
    
    # 1. Annotation analysis
    print("\n" + "="*80)
    print("PHASE 1: RAW ANNOTATION LOADING")
    print("="*80)
    
    ann_analyzer = AnnotationAnalyzer()
    ann_analyzer.analyze_qtdb(qtdb)
    ann_analyzer.analyze_ludb(ludb)
    
    # 2. Label mapping comparison
    print("\n" + "="*80)
    print("PHASE 2: LABEL MAPPING COMPARISON")
    print("="*80)
    
    LabelMappingValidator.analyze_ludb_mapping(ludb)
    
    # 3. Window validation analysis
    print("\n" + "="*80)
    print("PHASE 3: WINDOW CREATION & VALIDATION")
    print("="*80)
    
    win_analyzer = WindowValidationAnalyzer()
    win_analyzer.analyze_ludb_windows(ludb)
    
    # 4. Complete data flow on one record
    print("\n" + "="*80)
    print("PHASE 4: DETAILED DATA FLOW TRACE")
    print("="*80)
    
    if ludb:
        DataFlowTracer.trace_ludb_record(ludb[0])
    
    print("\n" + "="*80)
    print("INSPECTION COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

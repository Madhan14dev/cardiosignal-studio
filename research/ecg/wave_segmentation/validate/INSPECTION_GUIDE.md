# ECG Dataset Inspection Suite - Complete Guide

## Overview

This inspection suite traces your data through the complete pipeline to identify exactly where and why samples are being lost.

**Run time:** 2-5 minutes  
**Output:** Detailed diagnosis report  
**Accuracy:** Sample-level tracking (every annotation, every window, every rejection)

---

## What Gets Inspected

### Phase 1: Raw Annotation Loading
**Purpose:** Verify annotations are being read correctly from disk

**Checks:**
- Are QTDB annotation files loading?
- Are LUDB annotation files loading?
- What symbols are in each annotation file?
- How many annotations per record?

**Red flags:**
- ❌ No annotations loading from LUDB (missing files?)
- ❌ Very few annotations per record (incomplete data?)
- ❌ Unexpected symbol patterns (corrupted files?)

**Example output:**
```
QTDB ANNOTATION ANALYSIS
==================================================
sample_001:
  Annotation type: pu
  Total samples: 127
  Symbols found: {'N', 'p', 't'}
  First 15 annotations:
    00: sample= 1045 | symbol='p'
    01: sample= 1057 | symbol='N'
    02: sample= 1101 | symbol='t'
    ...
```

**What to look for:**
- Do QTDB and LUDB have similar annotation counts?
- Are symbols what you expect (p, N, t for LUDB)?

---

### Phase 2: Label Mapping Comparison (V1 vs V2)

**Purpose:** Identify data loss from case-sensitivity differences

**The problem:**
```
# V1 approach (handles both cases)
label_map = {
    "p": LABEL_P,    "P": LABEL_P,      ← Uppercase too!
    "N": LABEL_QRS,  "n": LABEL_QRS,
    "t": LABEL_T,    "T": LABEL_T
}

# V2 approach (only lowercase)
label_map = {
    "p": LABEL_P,
    "N": LABEL_QRS,
    "t": LABEL_T
}
# If annotation has "P" (uppercase), it gets MISSED in V2
```

**What gets compared:**
- Does V1 capture more QRS samples than V2?
- Does V1 capture more P waves?
- Does V1 capture more T waves?
- If YES → V2 is silently dropping uppercase annotations

**Example output:**
```
LUDB LABEL MAPPING COMPARISON (V1 vs V2)
==================================================
sample_001 (lead II):
  V1 mask sum: 4521 samples
  V2 mask sum: 3847 samples
  
  DIFFERENCES:
    BG → QRS: 245 samples     ← V2 lost QRS!
    BG → P: 429 samples       ← V2 lost P waves!
    Total loss: 674 samples (14.9%)
```

**Critical interpretation:**
- If masks are IDENTICAL → case sensitivity is NOT the problem
- If V2 < V1 → you're losing data due to case mismatch

---

### Phase 3: Window Creation & Validation Analysis

**Purpose:** Track windows from creation → rejection to find rejection reasons

**What happens:**
```
Signal (whole ECG record)
  ↓
Create sliding windows (6-sec, 50% overlap)
  ↓
For each window:
  - Apply cleaning (remove QRS fragments < 6 samples)
  - Cap oversized segments (> 35 samples)
  - Classify window type (QRS/P-only/T-only/background)
  - Run validation checks
  - Accept or reject
```

**Validation checks differ by version:**
```
V1 (Lenient):
  ✓ Allow pure background
  ✓ Check QRS fragments < 6 samples
  ✓ Check min annotation threshold (if enabled)

V2 (Strict):
  ✓ Allow pure background
  ✓ Check QRS fragments < 5 samples (stricter!)
  ✓ Check RR interval (NEW: rejects RR < 10 samples)
  ✓ Check min annotation threshold
```

**Example output:**
```
LUDB WINDOW VALIDATION ANALYSIS
==================================================
sample_001 (lead II):
  Total windows possible: 847
  V1 would accept: 612/847 (72%)
  V2 would accept: 488/847 (58%)
  Difference: 124 windows lost (14.6%)
  
  Rejection breakdown:
    V1 validation rejects: 45
    V2 validation rejects: 169 (extra: 124) ← RR interval!
    Min annotation rejects: 190
  
  Window types:
    QRS: 562 (66%)
    P_only: 12 (1%)
    T_only: 8 (1%)
    P+T: 23 (3%)
    BG: 242 (29%)
```

**Critical interpretation:**
- **Window type distribution:** Are most windows QRS-heavy? Are P/T-only windows rare?
- **Rejection count:** V2 is rejecting 124 more windows than V1 → why?
- **Reason breakdown:** Is it the RR check? The fragmentation check?

---

### Phase 4: Detailed Data Flow Trace

**Purpose:** Complete story of ONE record from raw annotation to final windows

**The trace covers:**
1. Raw annotation file loading
2. How many P/QRS/T samples in the original annotation file
3. How mask changes with V1 vs V2 label mapping
4. How many windows are created
5. How many windows pass V1 validation vs V2
6. Examples of windows that fail

**Example output:**
```
COMPLETE DATA FLOW: sample_001
================================================================================

1. LOAD STAGE
   Record: I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6 @ 500 Hz
   Signal length: 38450 samples
   Selected lead: II (index 1)
   Annotation file: .ii
   Annotations loaded: 381 samples  ← This is the raw annotation count

2. PREPROCESSING
   Resampled to: 250 Hz
   Signal length post-resample: 19225 samples

3. ANNOTATION MAPPING
   V1 mask (case-insensitive):
      QRS: 2156 samples
      P:   598 samples
      T:   743 samples
      Total: 3497 samples
   
   V2 mask (case-sensitive):
      QRS: 1912 samples
      P:   523 samples
      T:   651 samples
      Total: 3086 samples
   ⚠️  V2 lost 411 samples (11.7%)

4. WINDOW CREATION
   Window size: 1500 samples (6 sec @ 250 Hz)
   Total possible windows: 12
   Windows created: 12

5. VALIDATION & ACCEPTANCE
   V1 pipeline: 9/12 windows accepted (75%)
   V2 pipeline: 7/12 windows accepted (58%)
   Difference: 2 windows lost
   
   Rejection breakdown:
      V1 validation rejects: 0
      V2 validation rejects: 2 (reason: RR interval too small)
      Min annotation rejects: 1
   
   Examples of rejected windows (V2 only):
      Window 3: type=QRS, qrs=156, p=0, t=45, reason=validation
      Window 8: type=QRS, qrs=89, p=23, t=12, reason=validation
```

**Critical interpretation:**
- **11.7% loss at mapping stage:** Case sensitivity IS a problem for this record
- **RR interval rejections:** V2 is rejecting valid windows with close QRS beats
- **Windows lost:** From 12 possible → 9 (V1) or 7 (V2)

---

## How to Read the Inspection Output

### Step 1: Check Annotation Loading
```
QTDB: 105 records with annotations / 105 total  ✓ Good
LUDB: 203 records with annotations / 203 total  ✓ Good
```
If these don't match, some records have no annotations.

### Step 2: Check Label Mapping Impact
```
DIFFERENCES:
  BG → QRS: 245 samples
```
Translation: V2's case-sensitive mapping **lost 245 QRS samples**

Rule of thumb:
- If total loss > 5% → case sensitivity is a problem, use V1
- If total loss < 1% → not a problem, either version is fine

### Step 3: Check Window Rejection Reasons

Look for the divergence:
```
V1 validation rejects: 45
V2 validation rejects: 169 (extra: 124)
```

The "extra: 124" tells you **V2's new stricter rules are rejecting valid windows**.

To understand why, look at the rejection criteria:
- **RR < 10 samples:** Too strict? Ectopic beats exist
- **QRS < 5 samples:** Reasonable physiological limit
- **Min annotation < 10:** Reasonable quality threshold

### Step 4: Check Window Type Distribution
```
Window types:
  QRS: 562 (66%)
  P_only: 12 (1%)
  T_only: 8 (1%)
  P+T: 23 (3%)
  BG: 242 (29%)
```

**What this means:**
- **66% QRS:** Good coverage of main events
- **1% P_only:** Sparse P-wave-only windows (expected, physiologically rare outside QRS)
- **3% P+T (no QRS):** These are edges/transitions between beats
- **29% background:** About 1/3 of signal is quiescence (expected for 6-sec windows)

**Concern:** If P/T-only windows are being rejected, you're losing edge cases that could help the model generalize.

---

## Common Findings & What They Mean

### Finding 1: "V2 lost 411 samples (11.7%)"
**Meaning:** Case sensitivity is costing you ~12% of annotations

**Decision:**
- Switch to V1 (case-insensitive) label mapping
- Expected improvement: +11-15% more training samples

### Finding 2: "V2 validation rejects: 169 (extra: 124)"
**Meaning:** RR interval check is rejecting 124 windows that V1 accepts

**Questions to ask:**
- Are these windows with ectopic beats (physiologically valid)?
- What's the actual min RR interval in these windows?
- Is 10 samples (40 ms) too strict?

**Decision options:**
- Option A: Relax RR threshold to 8 samples (32 ms)
- Option B: Relax to 5 samples (20 ms) - risky, near noise floor
- Option C: Remove RR check entirely, trust QRS fragmentation check

### Finding 3: "Empty mask created (0 annotations)"
**Meaning:** Annotation file loaded, but zero waves mapped

**Causes:**
1. Case mismatch (annotation has "P" but code only maps "p")
2. Label mapping doesn't include that symbol
3. Annotations offset from signal (coordinate system mismatch)

**Debug:**
- Check what symbols are in the annotation file
- Verify those symbols are in your label_map

### Finding 4: "Zero windows from record with 1847 annotations"
**Meaning:** Annotations exist, but every window is rejected

**Causes:**
1. Annotations are too fragmented (many < 6 sample segments)
2. RR intervals too close (ectopic rhythm)
3. Min annotation threshold too high (need ≥10 samples per window)

**Solution:**
- Lower min annotation threshold
- Or accept that this record is too irregular for current validation rules

---

## Decision Framework

Use this to decide on fixes:

```
IF (V1 mask > V2 mask by > 5%)
  THEN: Case sensitivity is a problem
  ACTION: Use V1 label mapping (case-insensitive)

IF (V2 rejection count - V1 rejection count > 2%)
  THEN: Validation rules are too strict
  ACTION: Loosen validation (relax RR threshold or remove it)

IF (Window types show < 5% P-only + T-only windows)
  THEN: You're losing edge cases
  ACTION: Consider accepting min_annotation < 10 for sparse waves

IF (Empty masks for > 10% of records)
  THEN: Annotation loading or mapping problem
  ACTION: Debug with Phase 4 (data flow trace) on problem records
```

---

## Implementation: After Inspection

### Option 1: Use V1 Mapping (Recommended)
```python
label_map = {
    "p": LABEL_P, "P": LABEL_P,        # Both cases
    "N": LABEL_QRS, "n": LABEL_QRS,
    "t": LABEL_T, "T": LABEL_T
}
wave_type = ann.symbol[i + 1]         # Don't force lowercase
```

**Expected gain:** +10-15% more training samples

### Option 2: Relax Validation
```python
def validate_window(mask):
    qrs_idx = np.where(mask == LABEL_QRS)[0]
    
    if len(qrs_idx) == 0:
        return True  # Pure background OK
    
    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
    
    # Minimum width check (20 ms @ 250 Hz = 5 samples)
    for seg in segments:
        if len(seg) < 5:
            return False
    
    # RR check only if absolutely necessary (remove or relax)
    # if len(segments) > 1:
    #     centers = [int(np.mean(seg)) for seg in segments]
    #     rr = np.diff(centers)
    #     if np.min(rr) < 8:  # Relax from 10 to 8 if keeping
    #         return False
    
    return True
```

**Expected gain:** +5-20% depending on RR threshold change

### Option 3: Hybrid (Best)
- Use V1 case-insensitive mapping
- Use relaxed validation (remove RR check, keep 5-sample minimum)
- Lower min_annotation threshold to 8 (instead of 10)

**Expected cumulative gain:** +25-35% more training samples

---

## Troubleshooting

### "No records found"
```
QTDB: 0 records
```
From the wave segmentation directory, check that the dataset path exists.
```bash
ls -la dataset/qtdb
```

### "Annotations loading but masks are empty"
This means label mapping isn't recognizing the symbols.
- Run Phase 4 on a problematic record
- Check what symbols are in `ann.symbol`
- Add those symbols to `label_map`

### "Huge difference between V1 and V2"
Two likely causes:
1. **Case sensitivity:** Check if your annotations have uppercase letters
2. **RR validation too strict:** Check min RR interval in the data
   - Normal: 300-1000 ms (75-250 samples @ 250 Hz)
   - Ectopic: Can be 200-400 ms (50-100 samples)
   - Pathological: Can be < 200 ms (< 50 samples) - rare

---

## Summary: What You'll Learn

After running this inspection, you'll know:

✅ Are annotations loading correctly?
✅ Which version captures more data (V1 vs V2)?
✅ Why windows are being rejected?
✅ What percentage of data is lost at each stage?
✅ Which validation rules are most aggressive?
✅ Whether your dataset has balance issues?
✅ Specific records that are problematic?

---

## Next Action

Run the inspection from the wave segmentation directory.
```bash
bash validate/run_inspection.sh
```

Then review the output and fill in the report template.

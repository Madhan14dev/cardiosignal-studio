#!/usr/bin/env python3
"""
ECG Inspection Report Generator
================================
Creates a structured markdown report from inspection data
"""

from pathlib import Path
import os
from datetime import datetime

def create_report_template():
    """Generate a report template for manual/script output"""
    
    report = f"""# ECG Dataset Inspection Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Executive Summary
Document your findings here after running the inspection script.

---

## 1. ANNOTATION LOADING (Raw Data)

### QTDB Annotations
- [ ] Annotations loading successfully?
- [ ] Typical symbols found: ____
- [ ] Coverage: ____ records with annotations / ____ total

**Issues identified:**
```
(Paste relevant output here)
```

### LUDB Annotations
- [ ] Annotations loading successfully?
- [ ] Typical symbols found: ____
- [ ] Coverage: ____ records with annotations / ____ total

**Issues identified:**
```
(Paste relevant output here)
```

---

## 2. LABEL MAPPING VALIDATION

### Case Sensitivity Analysis

**LUDB Symbol Distribution:**
- Uppercase letters: ____ occurrences
- Lowercase letters: ____ occurrences
- Special characters: ____ occurrences

**Mapping approach comparison:**

| Metric | V1 (Case-insensitive) | V2 (Case-sensitive) |
|--------|----------------------|-------------------|
| P waves captured | _____ samples | _____ samples |
| QRS captured | _____ samples | _____ samples |
| T waves captured | _____ samples | _____ samples |
| Total mask coverage | _____ samples | _____ samples |
| Difference | **___%** loss | **___%** loss |

**Critical finding:**
```
Are V1 and V2 masks IDENTICAL for all records?
YES / NO

If NO, what's lost in V2?
```

---

## 3. WINDOW CREATION & VALIDATION

### Window Statistics

**Total possible windows (6-sec @ 250 Hz, 50% overlap):**
- QTDB: ________
- LUDB: ________

### Rejection Patterns

#### V1 Pipeline (Lenient)
| Rejection Reason | QTDB Count | LUDB Count |
|-----------------|-----------|-----------|
| QRS fragmentation (<6 samples) | ___ | ___ |
| Min annotation threshold (< 10) | ___ | ___ |
| Balance sampling | ___ | ___ |
| **Total rejected** | ___ | ___ |
| **Accepted** | ___ | ___ |

#### V2 Pipeline (Strict)
| Rejection Reason | QTDB Count | LUDB Count |
|-----------------|-----------|-----------|
| QRS fragmentation (<5 samples) | ___ | ___ |
| RR interval consistency (<10 samples) | ___ | ___ |
| Min annotation threshold | ___ | ___ |
| **Total rejected** | ___ | ___ |
| **Accepted** | ___ | ___ |

### Window Type Distribution

**LUDB breakdown (most important):**
- Windows with QRS: ______ (% of total)
- Windows with P+QRS: ______ (% of total)
- Windows with T+QRS: ______ (% of total)
- Windows with P+T (no QRS): ______ (% of total)
- Windows with P only: ______ (% of total)
- Windows with T only: ______ (% of total)
- Background only: ______ (% of total)

**Data loss analysis:**
- V1 accepts: ______ windows
- V2 accepts: ______ windows
- **Difference: ______ windows (___%)** ⚠️

---

## 4. DETAILED DATA FLOW EXAMPLE

### Sample Record: [Record name]

#### Stage 1: Raw Annotation File
- Total annotations: ____
- Symbols present: {list}
- Sample range: ____ - ____ @ ____ Hz

#### Stage 2: Label Mapping
| Label | V1 Samples | V2 Samples | Delta |
|-------|-----------|-----------|-------|
| QRS | ___ | ___ | ±___ |
| P | ___ | ___ | ±___ |
| T | ___ | ___ | ±___ |
| **Total** | **___** | **___** | **±___** |

#### Stage 3: Window Creation
- Windows created: ____
- Post-validation (V1): ____
- Post-validation (V2): ____
- **Windows lost: ____** (____%)

#### Stage 4: Rejection Breakdown
- Validation failures (V1): ____
- Validation failures (V2): ____ (additional failures)
- Min annotation rejects: ____

---

## 5. KEY FINDINGS & DIAGNOSIS

### Problem 1: Case Sensitivity Loss?
**Status:** [ ] NOT AN ISSUE | [X] BLEEDING DATA

If bleeding data:
- How many annotations are uppercase?
- What's the data loss percentage?
- **Recommendation:** Use V1 (case-insensitive) mapping

### Problem 2: RR Interval Validation Too Strict?
**Status:** [ ] NOT AN ISSUE | [X] POSSIBLE ISSUE

If problematic:
- How many valid P+T-only windows are rejected?
- How many windows with ectopic beats are rejected?
- Min RR value observed in valid medical data: ____
- **Recommendation:** Relax threshold to __ samples or remove check

### Problem 3: Empty Masks?
**Status:** [ ] NO EMPTY | [X] OCCASIONAL | [X] FREQUENT

If frequent:
- Records with zero annotation coverage: ____
- Typical cause: annotation files not matching lead selection?
- **Recommendation:** Investigate annotation file structure

### Problem 4: Window Type Imbalance?
**Status:** [ ] BALANCED | [X] IMBALANCED

If imbalanced:
- Most common window type: ____
- Least common: ____
- **Recommendation:** Use balanced sampling OR accept class imbalance for segmentation

---

## 6. ROOT CAUSE ANALYSIS

### Data Loss Sources (in order)

1. **[Cause #1]** → ___% loss
2. **[Cause #2]** → ___% loss
3. **[Cause #3]** → ___% loss

**Total data loss:** ___% from raw annotations to final dataset

---

## 7. RECOMMENDATIONS

### Immediate Actions
- [ ] Fix label mapping (V1 approach)
- [ ] Reconsider RR validation threshold
- [ ] Check annotation file completeness
- [ ] Add window type stratification

### Validation Rules (Proposed)

```python
# Recommended validation function
def validate_window_balanced(mask):
    '''Allow valid windows while maintaining physiological consistency'''
    qrs_idx = np.where(mask == LABEL_QRS)[0]
    
    if len(qrs_idx) == 0:
        return True  # Pure background is valid
    
    # Check for fragmentation
    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
    
    for seg in segments:
        if len(seg) < 5:  # Allow 5 samples @ 250 Hz = 20 ms minimum
            return False
    
    # Check RR consistency ONLY if multiple QRS complexes
    if len(segments) > 1:
        centers = [int(np.mean(seg)) for seg in segments]
        rr = np.diff(centers)
        
        # Reject only extreme cases (< 40 ms = impossible)
        # Allow ectopy (RR variation) up to 150ms / 300ms range
        if np.min(rr) < 10:  # 40 ms threshold
            return False
    
    return True
```

### Dataset Size Impact
- Current (V2): ______ windows
- Proposed (V1 + balanced validation): ______ windows
- **Change: +/- ____%**

---

## 8. NEXT STEPS

1. [ ] Run inspection script on FULL dataset (not just samples)
2. [ ] Generate ground truth statistics on label distribution
3. [ ] Test proposed validation rules
4. [ ] Measure model impact with different window acceptance policies
5. [ ] A/B test on actual segmentation model

---

## Appendix: Inspection Script Output

### Full Console Output
```
[Paste full inspection output here]
```

---

*Report generated for ECG segmentation dataset validation*
*Contact: [Your name/team]*
"""
    
    return report


def main():
    report = create_report_template()
    
    output_path = str(Path(__file__).resolve().parents[1] / "validate/ECG_INSPECTION_REPORT_TEMPLATE.md")
    with open(output_path, 'w') as f:
        f.write(report)
    
    print(f"Report template created: {output_path}")
    print("\nInstructions:")
    print("1. Run: python ecg_dataset_inspector.py > inspection_output.txt")
    print("2. Copy relevant sections into the report template")
    print("3. Fill in the analysis sections")
    print("4. Document your findings and recommendations")


if __name__ == "__main__":
    main()

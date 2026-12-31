from pathlib import Path
import wfdb
import glob
from collections import Counter, defaultdict
from tqdm import tqdm

# =========================================================
# CONFIG
# =========================================================

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]

QTDB_PATH = str(EXPERIMENT_DIR / "dataset/qtdb/**/*.hea")
LUDB_PATH = str(EXPERIMENT_DIR / "dataset/ludb/**/*.hea")

MAX_RECORDS = 50  # sample for analysis

# =========================================================
# STORAGE
# =========================================================

symbol_counter = Counter()
aux_counter = Counter()
symbol_aux_map = defaultdict(Counter)

# =========================================================
# PROCESS
# =========================================================

def analyze_record(rec_path):

    try:
        ann = wfdb.rdann(rec_path, "q1c")  # QTDB
    except:
        try:
            ann = wfdb.rdann(rec_path, "atr")  # LUDB fallback
        except:
            return

    for sym, aux in zip(ann.symbol, ann.aux_note):
        symbol_counter[sym] += 1

        aux_clean = (aux or "").strip()
        if aux_clean:
            aux_counter[aux_clean] += 1
            symbol_aux_map[sym][aux_clean] += 1


# =========================================================
# RUN
# =========================================================

records = glob.glob(QTDB_PATH, recursive=True) + glob.glob(LUDB_PATH, recursive=True)
records = [r[:-4] for r in records]

print(f"[INFO] Total records found: {len(records)}")

for rec in tqdm(records[:MAX_RECORDS]):
    analyze_record(rec)

# =========================================================
# OUTPUT
# =========================================================

print("\n=== SYMBOL DISTRIBUTION ===")
for k, v in symbol_counter.most_common(20):
    print(f"{k}: {v}")

print("\n=== AUX NOTE DISTRIBUTION ===")
for k, v in aux_counter.most_common(20):
    print(f"{k}: {v}")

print("\n=== SYMBOL → AUX MAP (Top Patterns) ===")
for sym, auxs in symbol_aux_map.items():
    print(f"\nSymbol: {sym}")
    for a, c in auxs.most_common(5):
        print(f"   {a}: {c}")

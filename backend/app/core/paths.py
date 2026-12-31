from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

WEIGHTS_DIR = BASE_DIR / "weights"

PCG_MODEL_PATH = WEIGHTS_DIR / "pcg_model.pt"
ECG_MODEL_PATH = WEIGHTS_DIR / "ecg_model.pt"

REPORTS_DIR = BASE_DIR / "reports"

TEMP_DIR = BASE_DIR / "temp"
TEMP_DIR.mkdir(exist_ok=True)
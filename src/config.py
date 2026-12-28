"""Project-wide settings. Change NUM_CLASSES to 3 to use Wake / NREM / REM."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("SLEEP_RAW_DIR", ROOT / "data" / "raw"))
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

EPOCH_SEC = 30          # standard sleep-scoring epoch length
N_FOLDS = 5             # subject-grouped cross-validation folds
SEED = 42
NUM_CLASSES = 4         # 4 = Wake/Light/Deep/REM, 3 = Wake/NREM/REM

# Raw PSG codes in the dataset: wake=0, N1=1, N2=2, N3=3, REM=5
_MAPS = {
    4: ({0: 0, 1: 1, 2: 1, 3: 2, 5: 3}, ["Wake", "Light", "Deep", "REM"]),
    3: ({0: 0, 1: 1, 2: 1, 3: 1, 5: 2}, ["Wake", "NREM", "REM"]),
}
LABEL_MAP, CLASS_NAMES = _MAPS[NUM_CLASSES]

for d in (PROCESSED_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

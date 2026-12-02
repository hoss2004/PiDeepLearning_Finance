"""Single source of truth for pipeline constants. Flat, no deps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "data" / "processed" / "daily_panel.csv"
KAGGLE_DIR = ROOT / "data" / "kaggle"

SEED = 7                 # determinism anchor for bootstrap/splits
HORIZONS = [1, 5, 10, 20]   # forecast horizons (sessions)
TRAIN_END = "2020-12-31"    # Kaggle: train <= 2020, calib 2021, test 2022
CAP = 0.15               # participation cap for sessions-to-exit
Z = 1.65                 # ~95% one-sided for horizon risk
ALPHAS = [0.10, 0.20]    # conformal miscoverage levels
RECENT_WEEKS = 5         # PDF-panel calibration window (2023–25 gap mitigation)
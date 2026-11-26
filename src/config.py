"""Shared paths and constants for the Home Credit XAI surrogate project."""
from pathlib import Path

# Raw data lives outside OneDrive (2.7 GB) so it is not synced.
DATA_DIR = Path(r"D:\data\home-credit")
PROCESSED_DIR = DATA_DIR / "processed"

# Small outputs (models, figures, tables) live with the assignment.
PROJECT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = OUT_DIR / "models"

for d in (PROCESSED_DIR, OUT_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "TARGET"
ID = "SK_ID_CURR"
HOLDOUT_FRAC = 0.20  # final untouched test set carved from application_train
N_FOLDS = 5

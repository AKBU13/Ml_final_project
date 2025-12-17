from pathlib import Path

# config.py est ici: mlOps_folder/data/src/config.py
# => racine projet = mlOps_folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

ARTIFACTS_DIR = PROJECT_ROOT / "models_artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42

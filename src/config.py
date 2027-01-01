"""Project paths and analysis constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "uslapseagent.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
RESUME_PATH = OUTPUT_DIR / "resume_pointers.json"

RANDOM_SEED = 2026
HORIZON_QUARTERS = 8
TRAIN_ISSUE_YEAR_MAX = 2003
HOLDOUT_ISSUE_YEAR_MIN = 2004
QUARTER_DAYS = 365.25 / 4.0

CAUSE_CODE = {
    "in-force": 0,
    "surrender": 1,
    "death": 2,
    "other": 3,
}

PRIMARY_FEATURES = [
    "acc.death.rider",
    "gender",
    "premium.frequency",
    "risk.state",
    "underwriting.age",
    "living.place",
    "annual.premium",
    "issue_year",
]

CATEGORICAL_FEATURES = [
    "acc.death.rider",
    "gender",
    "premium.frequency",
    "risk.state",
    "underwriting.age",
    "living.place",
]

TERMINATION_FIELDS = [
    "termination.cause",
    "surrender",
    "death",
    "other",
    "allcause",
]

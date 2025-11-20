from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

TARGET_COL = "default_payment_next_month"

# We still treat months 1–6 as the development (baseline) window.
BASELINE_MONTHS = list(range(1, 7))

# Months 7–12 are available for monitoring files (created in data_prep).
MONITOR_MONTHS = list(range(7, 13))

# Quarterly grouping of months.
QUARTERS = {
    "Q3": [7, 8, 9],
    "Q4": [10, 11, 12],
}

# Which quarters we want to monitor.
MONITOR_QUARTERS = list(QUARTERS.keys())

RANDOM_STATE = 42
TEST_SIZE = 0.3
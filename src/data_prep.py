"""Load the raw Kaggle dataset and create simulated monthly snapshots."""

import numpy as np
import pandas as pd

try:
    # When running as a module: python -m src.data_prep
    from .config import DATA_RAW, DATA_PROCESSED, TARGET_COL, BASELINE_MONTHS, MONITOR_MONTHS
except ImportError:
    # When running as a script: python src/data_prep.py
    from config import DATA_RAW, DATA_PROCESSED, TARGET_COL, BASELINE_MONTHS, MONITOR_MONTHS


def load_raw_data() -> pd.DataFrame:
    path = DATA_RAW / "UCI_Credit_Card.csv"
    df = pd.read_csv(path)

    # The original column name is a bit awkward, so we rename it.
    if "default.payment.next.month" in df.columns:
        df = df.rename(columns={"default.payment.next.month": TARGET_COL})

    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pick a sensible subset of features for the PD model.

    This is intentionally simple. You can extend it with more variables later
    if you want to experiment.
    """
    base_cols = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]

    available = [c for c in base_cols if c in df.columns]
    return df[available + [TARGET_COL]].copy()


def add_snapshot_month(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each record a synthetic 'snapshot month'.

    The underlying dataset is static. To demonstrate monitoring,
    we pretend that rows arrive across 12 months.
    """
    n = len(df)
    df["snapshot_month"] = (np.arange(n) % 12) + 1
    return df


def save_splits(df: pd.DataFrame) -> None:
    """Write out baseline and monitoring files."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    baseline = df[df["snapshot_month"].isin(BASELINE_MONTHS)]
    baseline.to_csv(DATA_PROCESSED / "dev_baseline.csv", index=False)

    for m in MONITOR_MONTHS:
        month_df = df[df["snapshot_month"] == m]
        if not month_df.empty:
            month_df.to_csv(DATA_PROCESSED / f"monitoring_month_{m:02d}.csv", index=False)


def main() -> None:
    df = load_raw_data()
    df = select_features(df)
    df = add_snapshot_month(df)
    save_splits(df)
    print("Data preparation complete.")


if __name__ == "__main__":
    main()

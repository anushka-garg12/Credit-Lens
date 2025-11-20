"""
Monthly + Quarterly monitoring for the PD model.

This script computes:
- AUC, KS, Gini
- Accuracy, Precision, Recall, F1 (using an optimized threshold)
- PSI (score + feature drift)
- Monthly and quarterly aggregated metrics

Outputs two files:
    reports/monitoring_summary.csv          (monthly)
    reports/quarterly_monitoring_summary.csv (quarterly)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

try:
    from .config import (
        DATA_PROCESSED,
        MODELS_DIR,
        REPORTS_DIR,
        CHARTS_DIR,
        TARGET_COL,
        MONITOR_MONTHS,
        QUARTERS,
        MONITOR_QUARTERS,
    )
    from .metrics import calculate_psi, auc_score, ks_statistic, gini_from_auc
except ImportError:
    from config import (
        DATA_PROCESSED,
        MODELS_DIR,
        REPORTS_DIR,
        CHARTS_DIR,
        TARGET_COL,
        MONITOR_MONTHS,
        QUARTERS,
        MONITOR_QUARTERS,
    )
    from metrics import calculate_psi, auc_score, ks_statistic, gini_from_auc


# ------------------------------------------------------
# Helper functions
# ------------------------------------------------------

def load_reference() -> pd.DataFrame:
    """Reference = validation sample from development window."""
    return pd.read_csv(DATA_PROCESSED / "reference_validation_sample.csv")


def load_model():
    obj = load(MODELS_DIR / "pd_model.pkl")
    return obj["pipeline"], obj["feature_cols"]


def score_data(model, feature_cols, df):
    return model.predict_proba(df[feature_cols])[:, 1]


def drift_label(psi):
    if np.isnan(psi):
        return "NA"
    if psi < 0.10:
        return "Low"
    if psi < 0.25:
        return "Medium"
    return "High"


def find_optimal_threshold(y_true, pd_scores):
    """
    Instead of using 0.5 (not meaningful in PD models),
    find a threshold that maximizes F1 on the reference set.
    """
    best_f1, best_t = 0, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        preds = (pd_scores >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, t
    return best_t


# ------------------------------------------------------
# Main Monitoring
# ------------------------------------------------------

def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_df = load_reference()
    model, feature_cols = load_model()

    ref_scores = ref_df["score"].values
    ref_y = ref_df[TARGET_COL].values

    # Find an optimal PD threshold using the baseline reference
    optimal_threshold = find_optimal_threshold(ref_y, ref_scores)

    ref_auc = auc_score(ref_y, ref_scores)
    ref_ks = ks_statistic(ref_y, ref_scores)
    ref_gini = gini_from_auc(ref_auc)

    monthly_rows = []

    # ------------------------------------------------------
    # MONTHLY MONITORING (M7–M12)
    # ------------------------------------------------------
    for month in MONITOR_MONTHS:
        path = DATA_PROCESSED / f"monitoring_month_{month:02d}.csv"
        if not path.exists():
            continue

        df_m = pd.read_csv(path)
        if df_m.empty:
            continue

        y = df_m[TARGET_COL].values
        scores = score_data(model, feature_cols, df_m)
        preds = (scores >= optimal_threshold).astype(int)

        auc_m = auc_score(y, scores)
        ks_m = ks_statistic(y, scores)
        gini_m = gini_from_auc(auc_m)

        psi_score = calculate_psi(ref_scores, scores)
        drift = drift_label(psi_score)

        # Performance metrics (classification-based)
        accuracy = accuracy_score(y, preds)
        precision = precision_score(y, preds, zero_division=0)
        recall = recall_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)

        # Feature drift
        feature_psis = {
            c: calculate_psi(ref_df[c].values, df_m[c].values)
            for c in feature_cols
        }

        monthly_rows.append({
            "month": month,
            "n_obs": len(df_m),
            "auc": auc_m,
            "ks": ks_m,
            "gini": gini_m,
            "score_psi": psi_score,
            "drift_level": drift,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "max_feature_psi": max(feature_psis.values()),
            "worst_feature": max(feature_psis, key=feature_psis.get),
            "optimal_threshold_used": optimal_threshold
        })

        # Score distribution plot
        fig, ax = plt.subplots()
        ax.hist(ref_scores, bins=30, alpha=0.5, density=True,
                label="Baseline (validation window)")
        ax.hist(scores, bins=30, alpha=0.5, density=True,
                label=f"Month {month} (monitoring)")
        ax.set_xlabel("Model score (PD)")
        ax.set_ylabel("Density")
        ax.set_title(f"Score distribution — Month {month}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / f"score_distribution_M{month}.png")
        plt.close(fig)

    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(REPORTS_DIR / "monitoring_summary.csv", index=False)

    # ------------------------------------------------------
    # QUARTERLY MONITORING (Q3, Q4)
    # ------------------------------------------------------
    quarterly_rows = []

    for q in MONITOR_QUARTERS:
        months = QUARTERS[q]

        dfs = []
        for m in months:
            p = DATA_PROCESSED / f"monitoring_month_{m:02d}.csv"
            if p.exists():
                dfs.append(pd.read_csv(p))

        if not dfs:
            continue

        df_q = pd.concat(dfs, ignore_index=True)
        y = df_q[TARGET_COL].values
        scores = score_data(model, feature_cols, df_q)
        preds = (scores >= optimal_threshold).astype(int)

        auc_q = auc_score(y, scores)
        ks_q = ks_statistic(y, scores)
        gini_q = gini_from_auc(auc_q)

        psi_score = calculate_psi(ref_scores, scores)
        drift = drift_label(psi_score)

        accuracy = accuracy_score(y, preds)
        precision = precision_score(y, preds, zero_division=0)
        recall = recall_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)

        feature_psis = {
            c: calculate_psi(ref_df[c].values, df_q[c].values)
            for c in feature_cols
        }

        quarterly_rows.append({
            "quarter": q,
            "n_obs": len(df_q),
            "auc": auc_q,
            "ks": ks_q,
            "gini": gini_q,
            "score_psi": psi_score,
            "drift_level": drift,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "max_feature_psi": max(feature_psis.values()),
            "worst_feature": max(feature_psis, key=feature_psis.get),
            "optimal_threshold_used": optimal_threshold
        })

        # Quarterly chart
        fig, ax = plt.subplots()
        ax.hist(ref_scores, bins=30, alpha=0.5, density=True,
                label="Baseline (validation window)")
        ax.hist(scores, bins=30, alpha=0.5, density=True,
                label=f"{q} (monitoring)")
        ax.set_xlabel("Model score (PD)")
        ax.set_ylabel("Density")
        ax.set_title(f"Score distribution — {q}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / f"score_distribution_{q}.png")
        plt.close(fig)

    quarterly_df = pd.DataFrame(quarterly_rows)
    quarterly_df.to_csv(REPORTS_DIR / "quarterly_monitoring_summary.csv", index=False)

    print("Monitoring complete. Monthly + Quarterly summaries generated.")


if __name__ == "__main__":
    main()
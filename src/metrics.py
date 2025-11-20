"""Evaluation and monitoring metrics for the PD model."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def calculate_psi(expected, actual, bins=10):
    """Compute PSI (Population Stability Index) between two numeric arrays.

    This version properly handles arrays of different lengths by cleaning
    each array independently before computing bin edges and bin counts.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Clean each array independently
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if expected.size == 0 or actual.size == 0:
        return np.nan

    # Use baseline quantiles as bin edges
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))

    if len(edges) <= 2:
        return 0.0

    # Helper that counts observations per bin
    def count_in_bins(x, edges_):
        idx = np.searchsorted(edges_, x, side="right") - 1
        idx = np.clip(idx, 0, len(edges_) - 2)
        return np.bincount(idx, minlength=len(edges_) - 1)

    exp_counts = count_in_bins(expected, edges)
    act_counts = count_in_bins(actual, edges)

    exp_pct = exp_counts / exp_counts.sum()
    act_pct = act_counts / act_counts.sum()

    mask = (exp_pct > 0) & (act_pct > 0)
    psi = np.sum((exp_pct[mask] - act_pct[mask]) * np.log(exp_pct[mask] / act_pct[mask]))

    return float(psi)


def ks_statistic(y_true, y_score) -> float:
    """Compute the KS statistic for binary classification.

    This is based on the separation between the cumulative distributions of
    scores for goods vs bads.
    """
    df = pd.DataFrame({"y_true": y_true, "score": y_score}).sort_values("score")

    df["cum_good"] = (df["y_true"] == 0).cumsum()
    df["cum_bad"] = (df["y_true"] == 1).cumsum()

    total_good = (df["y_true"] == 0).sum()
    total_bad = (df["y_true"] == 1).sum()

    if total_good == 0 or total_bad == 0:
        return np.nan

    df["cum_good_rate"] = df["cum_good"] / total_good
    df["cum_bad_rate"] = df["cum_bad"] / total_bad

    ks = (df["cum_bad_rate"] - df["cum_good_rate"]).abs().max()
    return float(ks)


def auc_score(y_true, y_score) -> float:
    """Thin wrapper around ROC AUC with basic error handling."""
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        # This happens if y_true has only one class
        return np.nan


def gini_from_auc(auc: float) -> float:
    """Gini is just a linear rescaling of AUC."""
    if auc is None or np.isnan(auc):
        return np.nan
    return float(2 * auc - 1)

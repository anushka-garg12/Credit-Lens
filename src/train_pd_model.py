"""Train a logistic regression PD model on the baseline window."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump

try:
    from .config import DATA_PROCESSED, MODELS_DIR, TARGET_COL, RANDOM_STATE, TEST_SIZE
    from .metrics import auc_score, ks_statistic, gini_from_auc
except ImportError:
    from config import DATA_PROCESSED, MODELS_DIR, TARGET_COL, RANDOM_STATE, TEST_SIZE
    from metrics import auc_score, ks_statistic, gini_from_auc


def load_baseline_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "dev_baseline.csv")


def build_model() -> Pipeline:
    """Set up a simple logistic regression pipeline with scaling."""
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "log_reg",
                LogisticRegression(
                    max_iter=1000,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    return pipe


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_baseline_data()
    feature_cols = [c for c in df.columns if c not in (TARGET_COL, "snapshot_month")]

    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model()
    model.fit(X_train, y_train)

    train_scores = model.predict_proba(X_train)[:, 1]
    valid_scores = model.predict_proba(X_valid)[:, 1]

    train_auc = auc_score(y_train, train_scores)
    valid_auc = auc_score(y_valid, valid_scores)

    train_ks = ks_statistic(y_train, train_scores)
    valid_ks = ks_statistic(y_valid, valid_scores)

    train_gini = gini_from_auc(train_auc)
    valid_gini = gini_from_auc(valid_auc)

    model_path = MODELS_DIR / "pd_model.pkl"
    dump(
        {
            "pipeline": model,
            "feature_cols": feature_cols,
        },
        model_path,
    )

    ref_df = X_valid.copy()
    ref_df[TARGET_COL] = y_valid.values
    ref_df["score"] = valid_scores
    ref_df.to_csv(DATA_PROCESSED / "reference_validation_sample.csv", index=False)

    print("Model training complete.")
    print(f"Train AUC:  {train_auc:.3f}, KS: {train_ks:.3f}, Gini: {train_gini:.3f}")
    print(f"Valid AUC:  {valid_auc:.3f}, KS: {valid_ks:.3f}, Gini: {valid_gini:.3f}")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()

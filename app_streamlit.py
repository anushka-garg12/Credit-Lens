"""
Credit Lens Dashboard
Monthly + Quarterly monitoring
Trend lines + explanations + improved labeling
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from src.config import REPORTS_DIR, CHARTS_DIR


def load_monthly():
    p = REPORTS_DIR / "monitoring_summary.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def load_quarterly():
    p = REPORTS_DIR / "quarterly_monitoring_summary.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def main():

    st.set_page_config(
        page_title="Credit Lens Monitoring",
        layout="wide"
    )

    st.title("Credit Lens — PD Model Monitoring Dashboard")

    st.markdown("""
    This dashboard provides monthly and quarterly monitoring of a PD model using:
    - **AUC / KS / Gini**
    - **Score & Feature PSI (drift)**
    - **Accuracy / Precision / Recall / F1** (using optimized threshold)
    """)

    # ------------------------------------------------------
    # Data load
    # ------------------------------------------------------

    monthly = load_monthly()
    quarterly = load_quarterly()

    view = st.radio(
        "Select Monitoring View:",
        ["Monthly Monitoring", "Quarterly Monitoring"],
        horizontal=True
    )

    # ------------------------------------------------------
    # Monthly Monitoring View
    # ------------------------------------------------------
    if view == "Monthly Monitoring":

        if monthly.empty:
            st.warning("Monthly monitoring summary not found.")
            return

        st.subheader("Monthly Monitoring Summary")
        st.dataframe(monthly, use_container_width=True)

        # Trend lines
        st.subheader("Monthly Trends")
        trend_cols = ["auc", "ks", "score_psi"]
        trend_data = monthly.set_index("month")[trend_cols]
        st.line_chart(trend_data)

        # Month selector
        st.subheader("Monthly Detail")
        month = st.selectbox("Select month:", monthly["month"].tolist())

        # Metrics
        row = monthly[monthly["month"] == month].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("AUC", f"{row['auc']:.3f}")
        c2.metric("KS", f"{row['ks']:.3f}")
        c3.metric("Score PSI", f"{row['score_psi']:.3f}")
        c4.metric("Drift", row["drift_level"])

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Accuracy", f"{row['accuracy']:.3f}")
        c6.metric("Precision", f"{row['precision']:.3f}")
        c7.metric("Recall", f"{row['recall']:.3f}")
        c8.metric("F1", f"{row['f1']:.3f}")

        # Chart
        chart_p = CHARTS_DIR / f"score_distribution_M{month}.png"
        if chart_p.exists():
            st.subheader("Score Distribution")
            st.image(str(chart_p))

    # ------------------------------------------------------
    # Quarterly Monitoring View
    # ------------------------------------------------------
    else:

        if quarterly.empty:
            st.warning("Quarterly monitoring summary not found.")
            return

        st.subheader("Quarterly Monitoring Summary")
        st.dataframe(quarterly, use_container_width=True)

        # Trend lines
        st.subheader("Quarterly Trends")
        trend_cols = ["auc", "ks", "score_psi"]
        trend_data = quarterly.set_index("quarter")[trend_cols]
        st.line_chart(trend_data)

        st.subheader("Quarter Detail")
        q = st.selectbox("Select quarter:", quarterly["quarter"].tolist())
        row = quarterly[quarterly["quarter"] == q].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("AUC", f"{row['auc']:.3f}")
        c2.metric("KS", f"{row['ks']:.3f}")
        c3.metric("Score PSI", f"{row['score_psi']:.3f}")
        c4.metric("Drift", row["drift_level"])

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Accuracy", f"{row['accuracy']:.3f}")
        c6.metric("Precision", f"{row['precision']:.3f}")
        c7.metric("Recall", f"{row['recall']:.3f}")
        c8.metric("F1", f"{row['f1']:.3f}")

        chart_p = CHARTS_DIR / f"score_distribution_{q}.png"
        if chart_p.exists():
            st.subheader("Score Distribution")
            st.image(str(chart_p))


if __name__ == "__main__":
    main()
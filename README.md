# Credit Lens – PD Model Monitoring

Credit Lens is an end-to-end example of a Probability of Default (PD) model monitoring framework. It uses the UCI Credit Card dataset to build a logistic regression model, simulate monthly and quarterly monitoring windows, calculate drift metrics, and serve an interactive Streamlit dashboard.

The project is intentionally written in a clear, human style so that hiring managers, data scientists, and model governance teams can easily read and understand how the system works.

---

## 1. Project Overview

Modern credit risk teams must monitor the stability and performance of PD models on a regular basis. This project demonstrates how to implement such monitoring in Python using:

* Logistic Regression (PD governance friendly)
* Monthly and Quarterly performance tracking
* PSI (score + feature drift)
* AUC, KS, Gini
* Accuracy, Precision, Recall, F1 (using an optimized threshold)
* A Streamlit dashboard that shows trends and score distributions

The workflow mirrors real-world model monitoring used in banks under Basel/IFRS9 expectations.

---

## 2. Folder Structure

```
Credit_Lens/
│
├── data/
│   ├── raw/                  # place UCI_Credit_Card.csv here
│   └── processed/            # generated monthly files + baseline
│
├── models/                   # trained logistic regression model
│
├── reports/
│   ├── charts/               # score distribution plots
│   ├── monitoring_summary.csv
│   └── quarterly_monitoring_summary.csv
│
├── src/
│   ├── config.py
│   ├── data_prep.py
│   ├── train_pd_model.py
│   ├── monitoring.py
│   └── run_all.py
│
├── app_streamlit.py          # dashboard application
├── requirements.txt
└── README.md
```

---

## 3. How to Run

### Step 1 — Install Dependencies

```
pip install -r requirements.txt
```

### Step 2 — Add dataset

Download the dataset from Kaggle:

[https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)

Place the file in:

```
data/raw/UCI_Credit_Card.csv
```

### Step 3 — Run the full pipeline

```
python -m src.run_all
```

This performs:

* Data prep
* Model training
* Monthly + Quarterly monitoring

### Step 4 — Launch the dashboard

```
streamlit run app_streamlit.py
```

---

## 4. Model Monitoring Logic (Human-level explanation)

### Baseline Window

Months 1–6 form the development/validation window used to train the model and establish baseline score distributions.

### Monitoring Windows

* Monthly: M7–M12
* Quarterly: Q3 and Q4 (aggregated)

### Drift

PSI is used to compare:

* Score drift
* Feature drift
  Values > 0.25 typically indicate meaningful drift.

### Performance

AUC and KS are the primary governance metrics.
Classification accuracy is included, but for PD models it is only meaningful when paired with an appropriate threshold (we automatically optimize one based on F1 score on the validation sample).

---

## 5. Key Features

* Realistic PD monitoring setup
* Clean, readable Python code
* Simple logistic regression for governance friendliness
* A complete dashboard for visual analysis
* Easy to extend for LGD/EAD or real-world systems
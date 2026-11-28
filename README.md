# Real-Time Fraud Detection in Credit Card Transactions

**Course:** Big Data Analytics (404)  
**Team Members:** Rija Faisal, Shahzaib Ali, Ahtisham Ul Hassan

---

## Project Overview

Credit card fraud causes significant financial losses for banks and merchants, while overly strict static rules block legitimate customers and create high false-alarm rates. This project implements an end-to-end **real-time credit card fraud detection pipeline** that ingests a continuous stream of incoming transactions, scores each record using a machine learning model, flags suspicious activity, and recommends automated actions.

Unlike static batch-only classification projects, this system separates **offline model training** from **online real-time inference**. Transactions are replayed in small micro-batches to simulate live payment traffic while tracking both detection quality (Precision, Recall, False Alarm Rate) and processing latency against an experimental **$100\text{ ms}$** performance goal.

---

## Analytics Scope

This project covers all three layers of data analytics:

- **Descriptive Analytics:** Analyzes historical transaction patterns to identify fraud hotspots across transaction amounts, hours of the day, merchant categories, and customer-to-merchant distances.
- **Predictive Analytics:** Scores incoming transactions in real time using supervised classification (and an anomaly-detection benchmark) to estimate the probability that a transaction is fraudulent.
- **Prescriptive Analytics:** Converts predicted fraud probabilities into actionable risk tiers so payment systems can respond proportionally rather than relying on a single hard block:
  - **Low Risk ($p < 0.30$):** Auto-approve transaction.
  - **Medium Risk ($0.30 \le p < 0.70$):** Hold briefly and trigger 2FA / OTP customer verification.
  - **High Risk ($p \ge 0.70$):** Auto-block transaction and alert a fraud analyst.

---

## Key Features

- **Data Cleaning & Feature Engineering:** Handles deduplication, type standardization, outlier analysis, temporal features (`hour`, `day_of_week`, `is_night`), log-scaled transaction amounts, and optional Haversine distance (`distance_km`) between cardholder and merchant locations.
- **Leakage-Free Chronological Split:** Splits transactions strictly by time (first 80% for training/validation, final 20% reserved as the unseen live stream) to mirror real-world deployment.
- **Imbalanced Modeling & Comparison:** Compares Logistic Regression (baseline), LightGBM / XGBoost (primary supervised model using class-imbalance weighting), and Isolation Forest (unsupervised anomaly detection).
- **Real-Time Micro-Batch Streaming:** Replays unseen test transactions in configurable micro-batches, scores them through a serialized Scikit-Learn pipeline, and logs per-batch and per-transaction latency.
- **Interactive Monitoring Dashboard:** Built with Streamlit and Plotly to display live transaction feeds, flagged alerts, rolling Precision/Recall/False Alarm KPIs, real-time latency charts versus the $100\text{ ms}$ target, EDA visuals, and adjustable risk thresholds.

---

## Dataset

- **Source:** Kaggle Sparkov Credit Card Transactions Dataset (`kartik2112/fraud-detection`)
- **Size:** Approximately 1.85 million transactions and 22 features (exceeding the minimum requirement of at least 10,000 rows and 8 features).
- **Key Fields Used:** Transaction timestamp (`trans_date_trans_time`), amount (`amt`), merchant category (`category`), cardholder & merchant coordinates (`lat`, `long`, `merch_lat`, `merch_long`), and binary fraud label (`is_fraud`).
- **Class Imbalance:** Roughly 0.5% fraudulent transactions, making Precision, Recall, F1-Score, PR-AUC, and False Positive Rate the primary evaluation metrics instead of plain accuracy.

---

## System Architecture

```text
[ Raw Dataset (Kaggle Sparkov CSV) ]
                 |
                 v
[ Cleaning, Feature Engineering & Chronological 80/20 Split ]
          |                                   |
    (80% Train Split)                  (20% Stream Test Split)
          |                                   |
          v                                   |
[ Offline EDA & Model Training ]              |
  - ColumnTransformer (Encode/Scale)          |
  - LightGBM / XGBoost / LogReg / IsoForest   |
  - Threshold Tuning (Low / Med / High)       |
          |                                   |
          v                                   |
[ Saved Pipeline (fraud_pipeline.joblib) ]    |
          |                                   |
          +----------------+------------------+
                           |
                           v
      [ Real-Time Micro-Batch Stream Processor ]
        - Scores incoming batches live
        - Assigns risk tier & prescriptive action
        - Logs latency (mean, p50, p95, p99 vs. 100 ms)
                           |
                           v
     [ Interactive Streamlit + Plotly Dashboard ]
       - Live Alerts Feed & KPI Metrics
       - Historical EDA & Model Comparison Tabs
```

---

## Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data Processing** | Pandas, NumPy, PyArrow (Parquet) |
| **Machine Learning** | Scikit-Learn, LightGBM / XGBoost, Joblib |
| **EDA & Visualization** | Matplotlib, Seaborn, Plotly |
| **Streaming & Latency** | Python Micro-Batch Stream Simulator (or PySpark Structured Streaming) |
| **Dashboard UI** | Streamlit |
| **Training Environment** | Google Colab (EDA & Training), Local Machine (Streaming & Latency Benchmarks) |

---

## Planned Repository Structure

```text
realtime-fraud-detection/
├── data/
│   ├── train.parquet                # Cleaned training split (80%)
│   └── stream_test.parquet          # Unseen held-out stream split (20%)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb   # Cleaning, feature engineering, EDA plots
│   └── 02_train_evaluate.ipynb      # Model training, comparison, threshold tuning
├── models/
│   └── fraud_pipeline.joblib        # Serialized preprocessing + ML model pipeline
├── src/
│   └── stream_processor.py          # Micro-batch stream scorer & latency logger
├── assets/
│   └── eda_plots/                   # Exported charts for report & slides
├── app.py                           # Interactive Streamlit monitoring dashboard
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
```

---

## Evaluation Metrics

1. **Precision:** Percentage of flagged transactions that are actually fraudulent (measures alert quality).
2. **Recall:** Percentage of actual fraudulent transactions successfully caught (measures fraud coverage).
3. **False Alarm Rate (FPR):** Percentage of legitimate transactions wrongly flagged (measures customer friction).
4. **PR-AUC & F1-Score:** Balanced performance metrics tailored for heavily imbalanced fraud data.
5. **Processing Latency (ms):** End-to-end preprocessing, scoring, and flagging time tracked via mean, p50, p95, and p99 latency against the experimental $100\text{ ms}$ target.

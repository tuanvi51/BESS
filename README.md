# JEPX 3-Day Multi-Horizon Electricity Price Interval Forecasting (BESS)

Machine Learning course project (Group 07 — Introduction to Machine Learning, HUST) focusing on **3-day ahead (144 half-hourly steps) electricity price interval forecasting** for the **Japan Electric Power Exchange (JEPX)** spot market and exceedance risk evaluation for Battery Energy Storage System (BESS) operations.

## Overview

- **Problem Formulation:** Given a complete 21-day historical window (`[D-21, D-1]`, 34 engineered causal features), predict the next 3 days (`144` 30-minute intervals: horizons `h1`, `h2`, `h3`) along with **90% / 80% / 70% Conformal Prediction intervals**.
- **Experimental Matrix:** Evaluates **25 Scaler × Model pairs** (5 scaling pipelines including Standard, MinMax, Robust, Yeo-Johnson, Decimal × 5 model families including Ridge, KNN, SVR, Random Forest, LightGBM) against **3 baselines** across a **4-season refit backtest** (`365` origins × `144` steps = `52,560` predictions per model).
- **Evaluation & Statistical Checks:** Point accuracy (`MAE`, `RMSE`, `SpikeMAE`, Spearman correlation), interval quality (`PICP`, `MPIW`, Interval Score, Pinball Loss), tail/safety exceedance risk (`CVaR95`, `Max_Exceedance`, severe-miss runs), Diebold–Mariano HAC tests, and 5-seed LightGBM stability checks.

## Highlight Result (`outputs_final/metrics_overall_28.csv`)

| Best Overall Pair | MAE | RMSE | PICP (90%) | Mean Interval Score | Backtest Scope |
|---|---:|---:|---:|---:|---|
| `P2_MinMax` + `M3_SVR` (`C=20, eps=0.2`) | `2.06` | `3.16` | `83.1%` | `11.83` | 365 origins × 144 steps (4 seasons) |

## Repository Structure

```text
├── Group07_Final_MultiHorizon_Interval.ipynb   # Main end-to-end training, backtest & inference notebook
├── Group07_Progress_Report.ipynb / .pdf        # Midterm progress report & baseline reproduction
├── JEPX_ML_Forecasting_DayAhead_24h_V9_Comprehensive.ipynb  # 24h day-ahead reference notebook
├── artifacts_final/                            # Saved seasonal model pipeline snapshots (.joblib)
├── figures_final/                              # 11 analysis plots (EDA, tuning, fan charts, safety, DM-HAC)
├── outputs_final/                              # 11 CSV metric & statistical test tables
├── references/                                 # Literature notes & reading roadmap
└── requirements.txt                            # Pinned Python dependencies
```

## Setup & Usage

```bash
pip install -r requirements.txt
jupyter notebook Group07_Final_MultiHorizon_Interval.ipynb
```

Key libraries: `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `statsmodels`, `jpholiday`, `matplotlib`, `seaborn`.

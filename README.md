# Kaufland Czech Republic · Fruit and vegetable demand

Work from Weeks 1 to 5 of the LEVEL3 Data Science track, a project with Kaufland: daily sales of fruit and vegetable
articles in Kaufland stores in the Czech Republic. The track covers market research, data preparation, clustering and
demand forecasting at chain and store level, deployment and monitoring.

> **The data is not included.** The Kaufland dataset is confidential. This repository contains only the code and a
> description of the approach: no data files, no derived tables or model outputs, and a notebook saved without its
> outputs (tables, charts and printed results). The text in the notebooks describes methods and decisions, not results.

## Contents

| File | Content |
| --- | --- |
| `01_weeks_1_to_3.ipynb` | Weeks 1 to 3 in one notebook: one section per week, one subsection per task part |
| `02_week4_store_forecasts.ipynb` | Week 4: store-level forecasts 3 days ahead with promotions, prices and the calendar; SHAP; global models |
| `03_week5_deployment_monitoring.ipynb` | Week 5: deployment and monitoring: saved models, drift detection, backtesting of retraining strategies, crisis simulation |
| `app.py` | Streamlit dashboard: article and store types (Week 2), forecasts (Week 3), store forecasts (Week 4), live forecasts with drift alerts (Week 5) |
| `forecast_pipeline.py` | the Week 4 features and global model as one module, shared by Week 5 and the dashboard |
| `drift.py` | drift checks (out-of-range share, PSI, level change) with per-series thresholds |
| `backtest.py` | day-by-day backtest of static, expanding-window and rolling-window retraining |
| `build_dataset.py` | the dataset build from the raw tables as reusable functions (used in Week 2) |
| `local_settings.example.json` | the format of the local settings file that holds the data-specific values |
| `requirements.txt` | the Python packages |

## Approach

| Week | Topic | Approach |
| --- | --- | --- |
| 1 | market research, one clean dataset, EDA | Czech retail market and the holiday law (as code, tested against the store calendar); seven raw tables joined into one row per store × article × day, with a rule for what a missing sale means (closed, not listed or zero demand) and a row check after every join; EDA of trend, season, weekday, holidays, local traditions, promotions, prices, stores, outliers and time-series characteristics |
| 2 | final dataset, features, clustering, dashboard | data-gap detection and a single training filter; scale-free behaviour features on two levels (articles and stores), transformed and z-scored; K-Means with k chosen by four measures and 500 starts, checked against data without groups; hierarchical clustering (Ward) as the alternative; Streamlit dashboard; K-Means from scratch in NumPy |
| 3 | aggregated forecasts 2 and 7 days ahead, MLflow | direct forecasting, one model per article and horizon; 40 candidate features from ACF and decomposition with two leakage tests; feature selection by time-series cross-validation with a noise rule; baselines, linear regression and gradient boosting with an absolute-error loss on scale-free inputs; random-search tuning with an honest check on an unseen year; every run logged in MLflow |
| 4 | store-level forecasts 3 days ahead (T+3), SHAP, global models | 45 candidate features in 14 groups (promotion plan, prices, closures, public calendar) encoded as numbers, two automatic leakage tests, selection by "keep unless clearly harmful" on 8 folds of 3 months; baselines and a promotion-aware rule; five model kinds compared, gradient boosting tuned, fit checked with learning curves; a new store without history forecast with a shared model and its own level (tested on earlier openings); local → pooled per article → one global model per Week 2 article type; SHAP and permutation importance by group; MLflow; dashboard view |
| 5 | deployment and monitoring | the Week 4 pipeline as a module and the saved models in a live dashboard view; drift detection with the check that suits each input (out of range, PSI, level change), thresholds per article and store from two normal years, tested with planted shifts; a day-by-day backtest of 14 retraining strategies (frequency × training window) and window averages, weighed against their cost; error analysis; a crisis simulation on a new year of data with four adjustments (retraining, recency weights, a level correction) |

The evaluation metrics are WMAPE (total absolute error / total sales) and BIAS (direction of the error).

## Re-running (only with access to the data)

1. Python 3.11 and the packages in `requirements.txt`.
2. The notebooks read the seven tables as `.parquet` files from a folder named `Data Week 1-4` (and, for the Week 5
   bonus, `Data Week 5`), next to the notebooks or in a parent folder.
3. Copy `local_settings.example.json` to `local_settings.json` and fill in the data-specific values.
4. Run `01_weeks_1_to_3.ipynb`, then `02_week4_store_forecasts.ipynb`, then `03_week5_deployment_monitoring.ipynb`, each from top to bottom: each one reads
   what the one before saved. Week 5 saves its backtests and reuses them on the next run (`RERUN_BACKTEST`,
   `RERUN_CRISIS`). Everything the notebooks write goes to `outputs/`.
5. The dashboard then starts with `streamlit run app.py --server.address localhost`; it runs locally only.

`Data Week*/`, `outputs/`, `local_settings.json`, the MLflow store and all data file types are listed in `.gitignore`,
so they cannot be committed by accident.

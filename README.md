# Kaufland Czech Republic · Fruit and vegetable demand

Work from Weeks 1 to 3 of the LEVEL3 Data Science track, a project with Kaufland: daily sales of fruit and vegetable
articles in Kaufland stores in the Czech Republic. The track covers market research, data preparation, clustering and
demand forecasting.

> **The data is not included.** The Kaufland dataset is confidential. This repository contains only the code and a
> description of the approach: no data files, no derived tables or model outputs, and a notebook saved without its
> outputs (tables, charts and printed results).

## Contents

| File | Content |
| --- | --- |
| `kaufland_weeks_1_to_3.ipynb` | the whole work in one notebook: one section per week, one subsection per task part |
| `app.py` | Streamlit dashboard: article and store types (Week 2) and forecasts (Week 3) |
| `build_dataset.py` | the dataset build from the raw tables as reusable functions (used in Week 2) |
| `local_settings.example.json` | the format of the local settings file that holds the data-specific values |
| `requirements.txt` | the Python packages |

## Approach

| Week | Topic | Approach |
| --- | --- | --- |
| 1 | market research, one clean dataset, EDA | Czech retail market and the holiday law (as code, tested against the store calendar); seven raw tables joined into one row per store × article × day, with a rule for what a missing sale means (closed, not listed or zero demand) and a row check after every join; EDA of trend, season, weekday, holidays, local traditions, promotions, prices, stores, outliers and time-series characteristics |
| 2 | final dataset, features, clustering, dashboard | data-gap detection and a single training filter; scale-free behaviour features on two levels (articles and stores), transformed and z-scored; K-Means with k chosen by four measures and 500 starts, checked against data without groups; hierarchical clustering (Ward) as the alternative; Streamlit dashboard; K-Means from scratch in NumPy |
| 3 | aggregated forecasts 2 and 7 days ahead, MLflow | direct forecasting, one model per article and horizon; 40 candidate features from ACF and decomposition with two leakage tests; feature selection by time-series cross-validation with a noise rule; baselines, linear regression and gradient boosting with an absolute-error loss on scale-free inputs; random-search tuning with an honest check on an unseen year; every run logged in MLflow |

The evaluation metrics are WMAPE (total absolute error / total sales) and BIAS (direction of the error).

## Re-running (only with access to the data)

1. Python 3.11 and the packages in `requirements.txt`.
2. The notebook reads the seven tables as `.parquet` files from a folder named `Data Week 1-4`, next to the notebook or
   in a parent folder.
3. Copy `local_settings.example.json` to `local_settings.json` and fill in the data-specific values.
4. Run all cells from top to bottom (about 10 minutes). Everything the notebook writes goes to `outputs/`.
5. The dashboard then starts with `streamlit run app.py --server.address localhost`; it runs locally only.

`Data Week*/`, `outputs/`, `local_settings.json`, the MLflow store and all data file types are listed in `.gitignore`,
so they cannot be committed by accident.

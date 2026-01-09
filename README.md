# Cryptocurrency Volatility Prediction

## Problem statement

Crypto markets move fast and are often unstable. This project predicts next-day volatility from historical OHLC, volume, and market cap data so traders and institutions can estimate risk and plan better.

## What this project does

- Builds a full ML pipeline: load -> clean -> create features -> train -> tune -> evaluate.
- Trains a RandomForest model to predict volatility magnitude (not price direction).
- Provides a Streamlit app for local prediction and simple risk insight.

## Project structure

```bash
application/
  app.py                         # Streamlit UI for predictions and risk insight

data/
  dataset.csv                    # Raw OHLCV + market cap data
  processed_crypto_data.csv      # Cleaned + feature-engineered data from the pipeline

docs/
  ml_assesment.pdf               # Assignment prompt and requirements

models/
  crypto_vol_model.pkl           # Trained RandomForest model
  scaler.pkl                     # RobustScaler used for feature scaling

notebooks/
  EDA.ipynb                      # Exploratory analysis and plots

steps/
  data_ingestion.py              # Load CSV, parse dates, sort by coin and date
  data_cleaning.py               # Remove duplicates, handle infs, drop key nulls
  data_preprocessing.py          # Build features (log_ret, vol, BB, ATR, liquidity)
  model_training.py              # Train and evaluate the RandomForest model
  model_tuning.py                # Optuna search for better hyperparameters
  model_inference.py             # Load artifacts and prepare prediction inputs

venv/                            # Local virtual environment (optional)

pipeline.py                      # End-to-end training pipeline runner
pipeline.log                     # Logs from pipeline execution
requirements.txt                 # Python dependencies
README.md                         # Project documentation
.gitignore                       # Git ignore rules
```

## Dataset

`data/dataset.csv` includes daily rows for many cryptocurrencies with columns like:

- date, crypto_name
- open, high, low, close
- volume, marketCap

The pipeline sorts by `crypto_name` and `date` so rolling features are computed correctly.

## Preprocessing (what the code does)

From `steps/data_ingestion.py` and `steps/data_cleaning.py`:

- Load CSV and parse the `date` column.
- Sort by coin and date for correct rolling calculations.
- Remove duplicates for the same coin/date.
- Replace infinite values with NaN and drop rows missing core fields (`close`, `volume`, `high`, `low`).

## Feature engineering (what the code does)

From `steps/data_preprocessing.py`:

- log_ret: log(close / previous close)
- vol_7d: 7-day rolling volatility of log returns
- Bollinger Bands: sma_20, upper_bb, lower_bb
- atr: 14-day Average True Range
- liq_ratio: volume / marketCap

Target:

- target_vol = next day’s vol_7d

Scaling:

- Uses RobustScaler and saves it to `models/scaler.pkl`.

## Model and evaluation

From `steps/model_training.py` and `steps/model_tuning.py`:

- Baseline model: RandomForestRegressor with default params.
- Metrics: RMSE, MAE, R2 on a time-based train/test split (80/20).
- Optional tuning: Optuna searches for better hyperparameters and retrains.

## Local deployment (Streamlit)

From `application/app.py` and `steps/model_inference.py`:

- The UI accepts a single-day OHLCV + market cap and selects a crypto asset.
- It derives the needed rolling indicators using that asset's history and calls the model.
- Output is next-day volatility magnitude and a simple risk label.

Run:

```
streamlit run application/app.py
```

## Setup

1. Create and activate a virtual environment
   Windows:

```
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies

```
pip install -r requirements.txt
```

## Run the pipeline

```
python pipeline.py
```

Outputs:

- `data/processed_crypto_data.csv`
- `models/crypto_vol_model.pkl`
- `models/scaler.pkl`

## Run the app locally

```
streamlit run application/app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## EDA

`notebooks/EDA.ipynb` includes summary stats and visualizations for trends, distributions, and correlations.

## Deliverables mapping

- Model: `models/crypto_vol_model.pkl` with RMSE/MAE/R2 printed in the pipeline logs.
- Data processing + features: `steps/data_cleaning.py`, `steps/data_preprocessing.py`.
- EDA report: `notebooks/EDA.ipynb`.
- Documentation: `README.md` and `docs/ml_assesment.pdf`.
- Deployment: Streamlit app in `application/app.py`.

## Notes and limitations

- The Streamlit app uses asset history from `data/dataset.csv` to compute rolling indicators.
- Predictions require a crypto asset that exists in the dataset.
- The model predicts volatility magnitude only (no direction forecast).

## Design philosophy and engineering choices

- Separation of concerns: each pipeline stage has its own script.
- Reproducibility: deterministic split, saved artifacts, logged metrics.
- Time-series correctness: no shuffling, no leakage.
- Deployability: same feature order and scaler used in training and inference.
- Explainability: uses financial indicators instead of black-box features.

## Why a pipeline-based architecture

Instead of one large script, the system is broken into clear stages:

Ingestion -> Cleaning -> Feature Engineering -> Training -> Tuning -> Inference

This makes it easier to debug, upgrade a single step, and rerun only what you need. `pipeline.py` provides one command to reproduce the full experiment.

## Script-by-script design (simple explanation)

### `steps/data_ingestion.py`

- Goal: centralize all raw-data assumptions.
- Choices: parse dates, sort by coin/date, fail fast if the file is missing.
- Why it matters: rolling calculations are wrong without strict ordering.

### `steps/data_cleaning.py`

- Goal: remove bad rows that would bias training.
- Choices: drop duplicates, replace infs, drop rows missing OHLCV fields.
- Why it matters: financial data errors can distort features and targets.

### `steps/data_preprocessing.py`

- Goal: build all features in one place so training and inference match.
- Features: log returns, rolling volatility, Bollinger Bands, ATR, liquidity ratio.
- Target: next day’s rolling volatility.
- Scaling: RobustScaler to reduce sensitivity to outliers.

### `steps/model_training.py`

- Goal: train a strong baseline model and report core metrics.
- Model choice: RandomForest handles non-linear patterns and noisy data well.
- Split: time-based 80/20 to avoid leakage.

### `steps/model_tuning.py`

- Goal: improve baseline performance efficiently.
- Optuna: faster search than grid search with limited trials.
- Validation: cross-validation on the training set only.

### `steps/model_inference.py`

- Goal: keep prediction logic separate from the app.
- Choices: fixed feature order, scaling applied before prediction.
- Note: uses asset history to compute rolling indicators for inference.

### `pipeline.py`

- Goal: run the full workflow from raw data to trained model.
- Handles: preprocessing, baseline training, tuning, retraining, logging.

### `application/app.py`

- Goal: simple UI that shows what the model sees.
- Features: selects asset, derives indicators from history, shows metrics, labels risk level.
- Safety: validates inputs and caches model loading.

## Input validation and type safety approach

While Python is dynamic, the project enforces structure by:

- Fixed feature order in `model_inference.py`.
- Explicit feature names for scaling and prediction.
- Controlled input dictionaries with safe defaults.

In a larger system, this could be replaced with TypedDict, Pydantic, or schema-based validation.

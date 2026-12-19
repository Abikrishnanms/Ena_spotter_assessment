# Freight Rate Prediction — Ena Spotter ML Assessment

A reproducible, leak-free machine learning pipeline to predict truckload freight rates (`posted_rate`) across 12,000 validation loads and generate the December 2025 daily rate forecast chart.

---

## 1. Project Overview

- **Objective**: Predict `posted_rate` ($) for individual freight loads using route/coordinate geometry, distance, equipment type, weight, calendar date, and market index.
- **Chronological Evaluation**:
  - Training split: `2025-01-01` to `2025-08-31` (38,477 loads)
  - Holdout test split: `2025-09-01` to `2025-10-31` (9,523 loads)
- **Selected Model**: `Hybrid Huber + XGBoost (Log-RPM L1)` (`FreightRateHybridModel(residual_backend="xgb")`), predicting `log(posted_rate / distance)` in two stages:
  1. **Stage 1 (`HuberRegressor` on scaled linear features)**: Captures secular upward time drift (`t`), market tightness (`market_index`), inverse/log distance, weight, and equipment effects so temporal drift extrapolates reliably beyond the training window.
  2. **Stage 2 (`XGBRegressor` with `reg:absoluteerror` on Stage-1 residuals)**: Captures nonlinear geographic geometry (`lat/lon`, `bearing`, `coord_sep`, `dist_ratio`), day-of-week seasonality, and quarter-end surges (`month_in_quarter`, `day_of_quarter`, `is_quarter_end_month`).
- **Key Audit Findings**:
  - **Target-Leakage / Regime-Shift Trap (`quote_signal`)**: `quote_signal` correlates at `+0.996` with `rate/mile` in Months 1, 2, 3, 6, 9, flips to `-0.993` in Months 4, 5, 7, 10, and becomes uncorrelated noise (`N(2.05, 0.22^2)`, `r = -0.014`) in Month 8 and Validation Months 11–12 (and is absent from `december-chart-inputs.csv`). Excluding `quote_signal` prevents severe generalization degradation.
  - **Unseen Cities**: `validation.csv` contains 8 cities absent from `train-test.csv` (affecting 1,447 / 12,000 = 12.1% of validation rows). Relying on continuous coordinate geometry rather than city one-hot memorization ensures full generalization.
  - **Consistent Preprocessing**: `CityCoordinateLookup` backfills missing city coordinates for `december-chart-inputs.csv` from training medians without modifying `validation.csv` coordinates or leaking validation data.

---

## 2. Repository Structure

```text
Ena_spotter_assesment/
├── data/
│   ├── raw/
│   │   ├── train-test.csv                      # 48,000 labeled dev loads (Jan–Oct 2025)
│   │   ├── validation.csv                      # 12,000 unlabeled eval loads (Nov–Dec 2025)
│   │   ├── validation-predictions-template.csv # Required output load_id template
│   │   └── december-chart-inputs.csv           # 31 fixed-route Dec 2025 inputs
│   └── processed/                              # Supporting cleaned CSVs from notebooks
├── models/
│   └── freight_rate_model.joblib               # Final refitted model (48,000 rows)
├── notebooks/
│   └── eda.ipynb                               # Reference EDA & data audit notebook
├── outputs/
│   ├── candidate_december.png                  # Chart produced by score.py
│   ├── december_predictions.csv                # Completed 31-day December CSV
│   ├── validation_predictions.csv              # Copy of 12,000 predictions
│   ├── model_comparison.csv                    # Chronological benchmark metrics
│   ├── holdout_category_breakdown.csv          # Error breakdown by rate tier
│   ├── training_metadata.json                  # Run metadata & selected metrics
│   └── *.png                                   # Diagnostic & audit figures
├── reports/
│   └── Freight_Rate_Prediction_Assessment_Report.pdf
├── src/
│   ├── preprocessing.py                        # Leak-free data cleaning
│   ├── feature_engineering.py                  # Coordinate lookup & shared features
│   ├── model_preparation.py                    # Hybrid estimator & sklearn pipeline
│   ├── train.py                                # Benchmark, evaluation & full refit
│   └── predict.py                              # Validation & December prediction CLI
├── validation_predictions.csv                  # Final 12,000 predictions (submission)
├── score.py                                    # Provided validation & chart script
├── requirements.txt                            # Python dependencies
└── README.md
```

---

## 3. Environment Setup

Requires **Python 3.12** (tested on Python 3.12.10).

```bash
# Create and activate a virtual environment
python -m venv .venv312

# Windows (PowerShell)
.\.venv312\Scripts\Activate.ps1

# Linux / macOS
source .venv312/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 4. How to Run the Pipeline

Run all commands from the repository root directory:

### Step 1: Train, Evaluate, and Refit the Model
Evaluates 11 baseline and hybrid models on the chronological holdout (`Jan–Aug 2025` -> `Sep–Oct 2025`), saves comparison metrics and diagnostic figures to `outputs/`, and refits the winning model on all 48,000 training records to `models/freight_rate_model.joblib`.

```bash
python -m src.train
```

### Step 2: Generate Validation and December Predictions
Produces `validation_predictions.csv` (12,000 rows, exact `load_id,predicted_rate` order) and `outputs/december_predictions.csv` (31 rows, 7 columns).

```bash
python -m src.predict
```

### Step 3: Verify Submission Files and Generate the December Chart
Runs the provided scorer to validate all constraints and generate `outputs/candidate_december.png`.

```bash
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs
```

---

## 5. Chronological Holdout Results (Sep–Oct 2025, n = 9,523)

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| **Hybrid Huber + XGB (Log-RPM L1)** | **91.02** | **630.05** | **0.8295** |
| Hybrid Huber + Blend (Log-RPM L1) | 91.36 | 630.17 | 0.8295 |
| Hybrid Huber + HGB (Log-RPM L1) | 92.09 | 630.33 | 0.8294 |
| Tuned Log-HGB | 122.31 | 637.88 | 0.8253 |
| Hist Gradient Boosting | 138.27 | 637.22 | 0.8256 |
| Ridge Regression | 148.34 | 638.25 | 0.8251 |
| Linear Regression | 148.66 | 638.29 | 0.8251 |
| Extra Trees | 155.39 | 651.84 | 0.8176 |
| Random Forest | 181.61 | 665.14 | 0.8100 |
| XGBoost (Raw Target) | 234.92 | 728.68 | 0.7720 |
| Baseline (Mean) | 1178.80 | 1526.23 | -0.0002 |

- **Normal-regime accuracy (`Below $5K`, 9,015 loads)**: MAE = **$51.24** (average actual `$2,187.31` vs. predicted `$2,181.05`).
- **`$5K–$10K` (484 loads)**: MAE = **$327.95**.
- **High-rate tail (`>$10K`, 24 loads)**: ~0.7% of development loads exhibit rate-per-mile > `$4/mi` without observable feature predictors (random-forest ROC-AUC = `0.483`). These stochastic tail loads dominate RMSE and are documented transparently in the assessment report.

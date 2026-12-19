"""Training, chronological evaluation, and full-data refit for freight rate prediction."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import CityCoordinateLookup, create_features
from src.model_preparation import FreightRateHybridModel, build_preprocessor
from src.preprocessing import clean_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SPLIT_DATE = pd.Timestamp("2025-09-01")
RATE_BINS = [0.0, 5000.0, 10000.0, 15000.0, 20000.0, float("inf")]
RATE_LABELS = ["Below 5K", "5K-10K", "10K-15K", "15K-20K", "Above 20K"]


class CleanFeaturePipeline(BaseEstimator, RegressorMixin):
    """Wrapper applying consistent cleaning, coordinate backfill, and preprocessing."""

    def __init__(self, estimator: BaseEstimator) -> None:
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CleanFeaturePipeline":
        cleaned = clean_data(X)
        self.coord_lookup_ = CityCoordinateLookup().fit(cleaned)
        featured = create_features(self.coord_lookup_.transform(cleaned))
        self.pipeline_ = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", self.estimator),
            ]
        )
        self.pipeline_.fit(featured, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cleaned = clean_data(X)
        featured = create_features(self.coord_lookup_.transform(cleaned))
        return self.pipeline_.predict(featured)


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def compute_category_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Actual": y_true,
            "Predicted": y_pred,
            "Absolute_Error": np.abs(y_true - y_pred),
        }
    )
    frame["Rate_Category"] = pd.cut(
        frame["Actual"],
        bins=RATE_BINS,
        labels=RATE_LABELS,
    )
    summary = (
        frame.groupby("Rate_Category", observed=True)
        .agg(
            Count=("Actual", "count"),
            MAE=("Absolute_Error", "mean"),
            RMSE=("Absolute_Error", lambda s: float(np.sqrt(np.mean(s**2)))),
            Average_Actual=("Actual", "mean"),
            Average_Predicted=("Predicted", "mean"),
        )
        .reset_index()
    )
    return summary


def save_diagnostic_plots(
    raw_df: pd.DataFrame,
    y_test: np.ndarray,
    best_preds: np.ndarray,
    outputs_dir: Path,
) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs Predicted scatter on chronological holdout
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=160)
    ax.scatter(y_test, best_preds, alpha=0.25, s=12, color="#064A56")
    lims = [0, max(float(y_test.max()), float(best_preds.max())) * 1.03]
    ax.plot(lims, lims, linestyle="--", color="#B83A2D", linewidth=1.4, label="Ideal y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("Chronological Holdout (Sep-Oct 2025): Actual vs Predicted", fontweight="bold")
    ax.set_xlabel("Actual Posted Rate ($)")
    ax.set_ylabel("Predicted Rate ($)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outputs_dir / "holdout_actual_vs_predicted.png")
    plt.close(fig)

    # 2. Quote signal non-stationarity audit chart
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["rpm"] = df["posted_rate"] / df["distance"]
    normal = df[(df["rpm"] <= 4.0) & (df["rpm"] >= 1.2)]
    corrs = [
        float(normal[normal["month"] == m]["quote_signal"].corr(normal[normal["month"] == m]["rpm"]))
        for m in range(1, 11)
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
    colors = ["#0B7A75" if c > 0.5 else ("#B83A2D" if c < -0.5 else "#6C757D") for c in corrs]
    ax.bar(range(1, 11), corrs, color=colors)
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Monthly Correlation: quote_signal vs Rate/Mile (Normal Loads)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Month (2025)")
    ax.set_ylabel("Pearson r (quote_signal, rate/mile)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outputs_dir / "monthly_quote_signal_audit.png")
    plt.close(fig)

    # 3. Rate-per-mile regime distribution highlighting high-rate stochastic loads
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
    ax.hist(df["rpm"].clip(upper=12.0), bins=70, color="#064A56", alpha=0.85)
    ax.axvline(4.0, color="#B83A2D", linestyle="--", linewidth=1.4, label="High-RPM tail (> $4.00/mi, 0.71% of loads)")
    ax.set_title("Distribution of Rate per Mile Across 48,000 Development Loads", fontweight="bold")
    ax.set_xlabel("Posted Rate / Distance ($/mile, clipped at 12)")
    ax.set_ylabel("Load Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outputs_dir / "high_rate_rpm_analysis.png")
    plt.close(fig)


def build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    return {
        "Baseline (Mean)": CleanFeaturePipeline(DummyRegressor(strategy="mean")),
        "Linear Regression": CleanFeaturePipeline(LinearRegression()),
        "Ridge Regression": CleanFeaturePipeline(Ridge(alpha=1.0)),
        "Random Forest": CleanFeaturePipeline(
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "Extra Trees": CleanFeaturePipeline(
            ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "Hist Gradient Boosting": CleanFeaturePipeline(
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=31,
                random_state=random_state,
            )
        ),
        "XGBoost (Raw Target)": CleanFeaturePipeline(
            XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "Tuned Log-HGB": TransformedTargetRegressor(
            regressor=CleanFeaturePipeline(
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=random_state,
                )
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Hybrid Huber + HGB (Log-RPM L1)": FreightRateHybridModel(
            residual_backend="hgb",
            random_state=random_state,
        ),
        "Hybrid Huber + XGB (Log-RPM L1)": FreightRateHybridModel(
            residual_backend="xgb",
            random_state=random_state,
        ),
        "Hybrid Huber + Blend (Log-RPM L1)": FreightRateHybridModel(
            residual_backend="blend",
            random_state=random_state,
        ),
    }


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "raw" / "train-test.csv"
    models_dir = PROJECT_ROOT / "models"
    outputs_dir = PROJECT_ROOT / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading development data from %s", data_path)
    raw_df = pd.read_csv(data_path)
    dates = pd.to_datetime(raw_df["date"], errors="coerce")

    train_mask = dates < SPLIT_DATE
    test_mask = dates >= SPLIT_DATE

    X_all = raw_df.drop(columns=["posted_rate"])
    y_all = raw_df["posted_rate"]

    X_train, y_train = X_all.loc[train_mask].copy(), y_all.loc[train_mask].copy()
    X_test, y_test = X_all.loc[test_mask].copy(), y_all.loc[test_mask].copy()

    logger.info(
        "Chronological split: train=%d (%s to %s), test=%d (%s to %s)",
        len(X_train),
        dates.loc[train_mask].min().date(),
        dates.loc[train_mask].max().date(),
        len(X_test),
        dates.loc[test_mask].min().date(),
        dates.loc[test_mask].max().date(),
    )

    candidates = build_candidate_models(random_state=42)
    comparison_rows: List[Dict[str, Any]] = []
    holdout_predictions: Dict[str, np.ndarray] = {}

    for name, model in candidates.items():
        logger.info("Training and evaluating: %s", name)
        model.fit(X_train, y_train)
        preds = np.asarray(model.predict(X_test), dtype=float)
        metrics = evaluate_metrics(y_test.to_numpy(dtype=float), preds)
        comparison_rows.append({"Model": name, **metrics})
        holdout_predictions[name] = preds
        logger.info(
            "  -> MAE=%.2f | RMSE=%.2f | R2=%.4f",
            metrics["MAE"],
            metrics["RMSE"],
            metrics["R2"],
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("MAE").reset_index(drop=True)
    comparison_df.to_csv(outputs_dir / "model_comparison.csv", index=False)
    print("\n=== Chronological Holdout Model Comparison (Sep-Oct 2025) ===")
    print(comparison_df.to_string(index=False))

    best_name = str(comparison_df.iloc[0]["Model"])
    best_preds = holdout_predictions[best_name]
    category_df = compute_category_breakdown(y_test.to_numpy(dtype=float), best_preds)
    category_df.to_csv(outputs_dir / "holdout_category_breakdown.csv", index=False)
    print(f"\n=== Rate Category Breakdown ({best_name}) ===")
    print(category_df.to_string(index=False))

    save_diagnostic_plots(raw_df, y_test.to_numpy(dtype=float), best_preds, outputs_dir)

    # Refit the selected best model on all 48,000 labeled development rows
    logger.info("Refitting selected model (%s) on all %d labeled rows...", best_name, len(X_all))
    final_model = build_candidate_models(random_state=42)[best_name]
    final_model.fit(X_all, y_all)

    model_path = models_dir / "freight_rate_model.joblib"
    joblib.dump(final_model, model_path)
    logger.info("Saved final refitted model to %s", model_path)

    metadata = {
        "selected_model": best_name,
        "train_rows_chronological": int(len(X_train)),
        "test_rows_chronological": int(len(X_test)),
        "full_refit_rows": int(len(X_all)),
        "split_date": str(SPLIT_DATE.date()),
        "holdout_metrics": comparison_df.iloc[0].to_dict(),
        "category_breakdown": category_df.to_dict(orient="records"),
    }
    with open(outputs_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()

"""Model preparation, hybrid trend+residual estimator, and baseline pipelines."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.feature_engineering import CityCoordinateLookup, create_features
from src.preprocessing import clean_data

NUMERIC_FEATURES: List[str] = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "inv_distance",
    "log_distance",
    "weight",
    "log_weight",
    "market_index",
    "distance_market_interaction",
    "t",
    "day_of_month",
    "is_weekend",
    "is_month_end",
    "dow_sin",
    "dow_cos",
    "dom_sin",
    "dom_cos",
    "month_in_quarter",
    "day_of_quarter",
    "is_quarter_end_month",
    "latitude_difference",
    "longitude_difference",
    "latitude_difference_abs",
    "longitude_difference_abs",
    "coordinate_separation",
    "distance_to_coordinate_ratio",
    "bearing",
    "mid_lat",
    "mid_lon",
]

CATEGORICAL_FEATURES: List[str] = ["equipment", "day_of_week"]

LINEAR_TREND_BASE_COLS: List[str] = [
    "t",
    "market_index",
    "inv_distance",
    "log_distance",
    "weight",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return clean engineered feature frame without target or identifier columns."""
    cleaned = clean_data(df)
    featured = create_features(cleaned)
    return featured


def build_preprocessor(
    numeric_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build an sklearn ColumnTransformer that imputes and encodes safely."""
    num_cols = numeric_cols if numeric_cols is not None else NUMERIC_FEATURES
    cat_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, num_cols),
            ("categorical", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


class FreightRateHybridModel(BaseEstimator, RegressorMixin):
    """Two-stage freight rate predictor operating on ``log(posted_rate / distance)``.

    Stage 1 fits a robust ``HuberRegressor`` on linear trend ``t``,
    ``market_index``, distance transforms, weight, and equipment indicators so
    temporal drift extrapolates reliably beyond the training window.

    Stage 2 fits a tree-based residual model (``xgb``, ``hgb``, or ``blend``)
    with L1 (absolute error) loss on all non-``t`` features to capture
    nonlinear geographic, equipment, day-of-week, and quarter-end effects.

    Predictions are returned in dollars as ``exp(pred_log_rpm) * distance``,
    guaranteeing strictly positive finite rates.
    """

    def __init__(
        self,
        residual_backend: str = "xgb",
        random_state: int = 42,
    ) -> None:
        self.residual_backend = residual_backend
        self.random_state = random_state

    def _transform_inputs(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        cleaned = clean_data(X)
        if fit:
            self.coord_lookup_ = CityCoordinateLookup().fit(cleaned)
        with_coords = self.coord_lookup_.transform(cleaned)
        return create_features(with_coords)

    def _build_feature_matrix(self, featured: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        if fit:
            self.preprocessor_ = build_preprocessor()
            arr = self.preprocessor_.fit_transform(featured)
            self.feature_names_ = list(self.preprocessor_.get_feature_names_out())
        else:
            arr = self.preprocessor_.transform(featured)

        return pd.DataFrame(arr, columns=self.feature_names_, index=featured.index)

    def _select_linear_cols(self, feature_names: List[str]) -> List[str]:
        cols = [f"numeric__{c}" for c in LINEAR_TREND_BASE_COLS]
        equip_cols = sorted(
            c
            for c in feature_names
            if c.startswith("categorical__equipment_")
            and not c.endswith("_Dry Van")
        )
        return cols + equip_cols

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FreightRateHybridModel":
        featured = self._transform_inputs(X, fit=True)
        X_mat = self._build_feature_matrix(featured, fit=True)

        distances = featured["distance"].to_numpy(dtype=float)
        y_arr = np.asarray(y, dtype=float)
        y_log_rpm = np.log(np.maximum(y_arr, 1e-3) / distances)

        self.linear_cols_ = self._select_linear_cols(self.feature_names_)
        self.tree_cols_ = [c for c in self.feature_names_ if c != "numeric__t"]

        self.linear_model_ = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("huber", HuberRegressor(max_iter=1000, alpha=10.0)),
            ]
        )
        self.linear_model_.fit(X_mat[self.linear_cols_], y_log_rpm)
        residuals = y_log_rpm - self.linear_model_.predict(X_mat[self.linear_cols_])

        X_tree = X_mat[self.tree_cols_]
        self.hgb_model_ = None
        self.xgb_model_ = None

        if self.residual_backend in ("hgb", "blend"):
            self.hgb_model_ = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=350,
                learning_rate=0.05,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=self.random_state,
            )
            self.hgb_model_.fit(X_tree, residuals)

        if self.residual_backend in ("xgb", "blend"):
            self.xgb_model_ = XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=self.random_state,
            )
            self.xgb_model_.fit(X_tree, residuals)

        if self.hgb_model_ is None and self.xgb_model_ is None:
            raise ValueError(f"Unsupported residual_backend: {self.residual_backend}")

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        featured = self._transform_inputs(X, fit=False)
        X_mat = self._build_feature_matrix(featured, fit=False)
        distances = featured["distance"].to_numpy(dtype=float)

        pred_log = self.linear_model_.predict(X_mat[self.linear_cols_])
        X_tree = X_mat[self.tree_cols_]

        if self.residual_backend == "hgb":
            pred_res = self.hgb_model_.predict(X_tree)
        elif self.residual_backend == "xgb":
            pred_res = self.xgb_model_.predict(X_tree)
        else:
            pred_res = 0.5 * (
                self.hgb_model_.predict(X_tree) + self.xgb_model_.predict(X_tree)
            )

        preds = np.exp(pred_log + pred_res) * distances
        return np.clip(preds, 1e-2, None)

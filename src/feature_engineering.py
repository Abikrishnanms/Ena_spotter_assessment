"""Consistent feature engineering shared across training, validation, and chart inputs."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

REFERENCE_DATE = pd.Timestamp("2025-01-01")


class CityCoordinateLookup(BaseEstimator, TransformerMixin):
    """Learn city -> (lat, lon) mapping from training data to backfill missing coords.

    For inputs like ``december-chart-inputs.csv`` that omit coordinate columns,
    known city coordinates learned during ``fit`` are populated. Existing
    coordinates (including those for unseen cities in ``validation.csv``) are
    always preserved.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "CityCoordinateLookup":
        self.city_coords_: Dict[str, Tuple[float, float]] = {}

        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(X.columns):
            pickup_df = X[["pickup", "pickup_lat", "pickup_lon"]].dropna()
            for city, grp in pickup_df.groupby("pickup"):
                self.city_coords_[str(city)] = (
                    float(grp["pickup_lat"].median()),
                    float(grp["pickup_lon"].median()),
                )

        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(X.columns):
            delivery_df = X[["delivery", "delivery_lat", "delivery_lon"]].dropna()
            for city, grp in delivery_df.groupby("delivery"):
                self.city_coords_.setdefault(
                    str(city),
                    (
                        float(grp["delivery_lat"].median()),
                        float(grp["delivery_lon"].median()),
                    ),
                )

        if {"pickup_lat", "pickup_lon"}.issubset(X.columns):
            self.default_coords_ = (
                float(X["pickup_lat"].median()),
                float(X["pickup_lon"].median()),
            )
        else:
            self.default_coords_ = (0.0, 0.0)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        coord_cols = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")
        for col in coord_cols:
            if col not in out.columns:
                out[col] = np.nan

        for prefix, city_col in (("pickup", "pickup"), ("delivery", "delivery")):
            lat_col = f"{prefix}_lat"
            lon_col = f"{prefix}_lon"
            if city_col in out.columns:
                missing_lat = out[lat_col].isna()
                missing_lon = out[lon_col].isna()
                if missing_lat.any():
                    mapped_lat = out.loc[missing_lat, city_col].astype(str).map(
                        lambda c: self.city_coords_.get(c, self.default_coords_)[0]
                    )
                    out.loc[missing_lat, lat_col] = mapped_lat.astype(float)
                if missing_lon.any():
                    mapped_lon = out.loc[missing_lon, city_col].astype(str).map(
                        lambda c: self.city_coords_.get(c, self.default_coords_)[1]
                    )
                    out.loc[missing_lon, lon_col] = mapped_lon.astype(float)

        return out


def create_features(
    df: pd.DataFrame,
    reference_date: pd.Timestamp = REFERENCE_DATE,
) -> pd.DataFrame:
    """Create leak-free temporal, spatial, load, and market features.

    Note: ``quote_signal`` is intentionally excluded because audit analysis
    showed it is a non-stationary target-proxy trap in training months and
    uncorrelated noise in Month 8 and Validation Months 11–12 (and absent from
    December chart inputs).
    """
    out = df.copy()

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        raise ValueError("Input contains invalid or missing dates.")

    # Temporal features (including quarter-end cycle for Mar/Jun/Sep/Dec)
    out["t"] = (out["date"] - reference_date).dt.days.astype(float)
    out["month"] = out["date"].dt.month.astype(int)
    out["day_of_week"] = out["date"].dt.day_of_week.astype(int)
    out["day_of_month"] = out["date"].dt.day.astype(float)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(float)
    out["is_month_end"] = (out["day_of_month"] >= 25).astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dom_sin"] = np.sin(2.0 * np.pi * out["day_of_month"] / 31.0)
    out["dom_cos"] = np.cos(2.0 * np.pi * out["day_of_month"] / 31.0)

    q_start = pd.to_datetime(
        {
            "year": out["date"].dt.year,
            "month": ((out["month"] - 1) // 3) * 3 + 1,
            "day": 1,
        }
    )
    out["month_in_quarter"] = ((out["month"] - 1) % 3 + 1).astype(float)
    out["day_of_quarter"] = (out["date"] - q_start).dt.days.astype(float)
    out["is_quarter_end_month"] = (out["month"] % 3 == 0).astype(float)

    # Spatial features
    out["latitude_difference"] = out["delivery_lat"] - out["pickup_lat"]
    out["longitude_difference"] = out["delivery_lon"] - out["pickup_lon"]
    out["latitude_difference_abs"] = out["latitude_difference"].abs()
    out["longitude_difference_abs"] = out["longitude_difference"].abs()
    out["coordinate_separation"] = np.sqrt(
        out["latitude_difference"] ** 2 + out["longitude_difference"] ** 2
    )
    out["distance_to_coordinate_ratio"] = out["distance"] / out[
        "coordinate_separation"
    ].replace(0, np.nan)
    out["bearing"] = np.arctan2(out["longitude_difference"], out["latitude_difference"])
    out["mid_lat"] = 0.5 * (out["pickup_lat"] + out["delivery_lat"])
    out["mid_lon"] = 0.5 * (out["pickup_lon"] + out["delivery_lon"])

    # Load and market features
    out["inv_distance"] = 1.0 / out["distance"]
    out["log_distance"] = np.log(out["distance"])
    out["log_weight"] = np.log1p(out["weight"])

    if "market_index" not in out.columns:
        out["market_index"] = np.nan
    out["distance_market_interaction"] = out["distance"] * out["market_index"]

    return out

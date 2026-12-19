"""Generate validated predictions for validation.csv and december-chart-inputs.csv."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def generate_validation_predictions(
    model,
    validation_path: Path,
    template_path: Path,
    output_paths: list[Path],
) -> pd.DataFrame:
    val_df = pd.read_csv(validation_path)
    template_df = pd.read_csv(template_path)

    if len(val_df) != len(template_df):
        raise ValueError(
            f"Row count mismatch: validation={len(val_df)}, template={len(template_df)}"
        )

    preds = np.asarray(model.predict(val_df), dtype=float)
    if not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("Generated validation predictions contain non-finite or non-positive values.")

    pred_map = pd.Series(preds, index=val_df["load_id"].astype(str))
    out_df = template_df[["load_id"]].copy()
    out_df["predicted_rate"] = out_df["load_id"].astype(str).map(pred_map)

    if out_df["predicted_rate"].isna().any():
        raise ValueError("Some template load_id values were missing from validation.csv.")

    out_df["predicted_rate"] = out_df["predicted_rate"].round(2)

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(path, index=False)
        logger.info("Saved %d validation predictions to %s", len(out_df), path)

    return out_df


def generate_december_predictions(
    model,
    december_input_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    dec_df = pd.read_csv(december_input_path)
    expected_cols = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]
    if list(dec_df.columns) != expected_cols:
        raise ValueError(
            f"Unexpected December input columns: {list(dec_df.columns)} != {expected_cols}"
        )

    preds = np.asarray(model.predict(dec_df), dtype=float)
    if not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("Generated December predictions contain non-finite or non-positive values.")

    out_df = dec_df.copy()
    out_df["predicted_rate"] = np.round(preds, 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logger.info("Saved %d December chart predictions to %s", len(out_df), output_path)
    return out_df


def main() -> None:
    model_path = PROJECT_ROOT / "models" / "freight_rate_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )

    logger.info("Loading trained model from %s", model_path)
    model = joblib.load(model_path)

    val_out = generate_validation_predictions(
        model=model,
        validation_path=PROJECT_ROOT / "data" / "raw" / "validation.csv",
        template_path=PROJECT_ROOT / "data" / "raw" / "validation-predictions-template.csv",
        output_paths=[
            PROJECT_ROOT / "validation_predictions.csv",
            PROJECT_ROOT / "outputs" / "validation_predictions.csv",
        ],
    )

    dec_out = generate_december_predictions(
        model=model,
        december_input_path=PROJECT_ROOT / "data" / "raw" / "december-chart-inputs.csv",
        output_path=PROJECT_ROOT / "outputs" / "december_predictions.csv",
    )

    print("\n=== Validation Predictions Summary ===")
    print(val_out["predicted_rate"].describe())
    print("\n=== December Chart Predictions Summary ===")
    print(dec_out[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()

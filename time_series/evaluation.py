from __future__ import annotations

import math

import numpy as np
import pandas as pd


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    actual_values = actual.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)
    mae = float(np.mean(np.abs(actual_values - predicted_values)))
    rmse = float(math.sqrt(np.mean((actual_values - predicted_values) ** 2)))
    safe_actual = np.where(actual_values == 0, np.nan, actual_values)
    mape = float(np.nanmean(np.abs((actual_values - predicted_values) / safe_actual)) * 100.0)
    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
    }


def merge_actual_and_prediction(
    actual_df: pd.DataFrame,
    prediction_df: pd.DataFrame,
    *,
    ds_col: str,
    y_col: str,
    model_name: str,
) -> pd.DataFrame:
    merged = actual_df[[ds_col, y_col]].merge(
        prediction_df[[ds_col, "yhat"]],
        on=ds_col,
        how="left",
    )
    merged["model_name"] = model_name
    return merged


from __future__ import annotations

import pandas as pd
import pytest

pandas = pytest.importorskip("pandas")

from time_series.config import DataConfig, FeatureConfig
from time_series.data import load_timeseries_frame, train_valid_split
from time_series.features import build_feature_frame, feature_columns


def test_load_sample_data():
    config = DataConfig(
        path="time_series/data/sample_demand.csv",
        exogenous_columns=["promo", "temperature"],
    )
    df = load_timeseries_frame(config)
    assert not df.empty
    assert list(df.columns) == ["ds", "y", "promo", "temperature"]
    assert pd.api.types.is_datetime64_any_dtype(df["ds"])


def test_feature_columns_and_frame():
    df = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=20, freq="D"),
            "y": range(20),
            "promo": [0] * 20,
        }
    )
    data_config = DataConfig(path="unused.csv", exogenous_columns=["promo"])
    feature_config = FeatureConfig(lags=[1, 7], rolling_windows=[3])
    frame = build_feature_frame(df, data_config, feature_config)
    cols = feature_columns(data_config, feature_config)
    assert "_lag_1" in frame.columns
    assert "_rolling_mean_3" in frame.columns
    assert "promo" in cols


def test_train_valid_split_is_temporal():
    df = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=10, freq="D"),
            "y": range(10),
        }
    )
    config = DataConfig(path="unused.csv")
    train_df, valid_df = train_valid_split(df, config, horizon=3)
    assert train_df["ds"].max() < valid_df["ds"].min()
    assert len(valid_df) == 3


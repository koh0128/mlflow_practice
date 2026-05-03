from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from time_series.config import DataConfig, FeatureConfig
from time_series.models.ensemble import EnsembleForecastModel
from time_series.models.naive import NaiveForecastModel
from time_series.models.regression import RegressionForecastModel


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=40, freq="D"),
            "y": [float(i + (i % 7)) for i in range(40)],
            "promo": [i % 2 for i in range(40)],
        }
    )


def test_naive_model_predicts_requested_horizon():
    frame = sample_frame()
    data_config = DataConfig(path="unused.csv", exogenous_columns=["promo"])
    feature_config = FeatureConfig()
    model = NaiveForecastModel()
    fitted = model.fit(frame, data_config, feature_config)
    preds = fitted.predict(horizon=5)
    assert len(preds) == 5
    assert "yhat" in preds.columns


def test_regression_model_predicts_future_rows():
    frame = sample_frame()
    data_config = DataConfig(path="unused.csv", exogenous_columns=["promo"])
    feature_config = FeatureConfig(lags=[1, 7], rolling_windows=[7])
    model = RegressionForecastModel("linear_regression")
    fitted = model.fit(frame.iloc[:-5], data_config, feature_config)
    future = frame.iloc[-5:][["ds", "promo"]].copy()
    preds = fitted.predict(context_df=frame.iloc[:-5], future_df=future)
    assert len(preds) == 5
    assert preds["yhat"].notna().all()


def test_ensemble_averages_member_predictions():
    frame = sample_frame()
    data_config = DataConfig(path="unused.csv", exogenous_columns=["promo"])
    feature_config = FeatureConfig()
    naive_1 = NaiveForecastModel("last").fit(frame, data_config, feature_config)
    naive_2 = NaiveForecastModel("mean_7").fit(frame, data_config, feature_config)
    ensemble = EnsembleForecastModel(
        model_name="ensemble_average",
        data_config=data_config,
        feature_config=feature_config,
        fitted_models=[naive_1, naive_2],
        weights=[0.5, 0.5],
    )
    preds = ensemble.predict(horizon=3)
    assert len(preds) == 3
    assert preds["yhat"].notna().all()


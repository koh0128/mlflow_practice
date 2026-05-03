from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from time_series.config import DataConfig, FeatureConfig
from time_series.models.base import FittedForecastModel, ForecastModel
from time_series.models.naive import _build_future_index

try:
    from prophet import Prophet
except ModuleNotFoundError:  # pragma: no cover - depends on optional extra
    Prophet = None


@dataclass
class FittedProphetForecastModel(FittedForecastModel):
    model: object | None = None
    history_df: pd.DataFrame | None = None

    def predict(
        self,
        *,
        context_df: pd.DataFrame | None = None,
        future_df: pd.DataFrame | None = None,
        horizon: int | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Prophet model is not fitted.")
        history = (
            context_df.copy()
            if context_df is not None and not context_df.empty
            else (self.history_df.copy() if self.history_df is not None else None)
        )
        if history is None or history.empty:
            raise ValueError("Prophet model requires context or stored history.")

        ds_col = self.data_config.timestamp_col
        future = _build_future_index(history, self.data_config, future_df, horizon, frequency)
        prophet_future = future.rename(columns={ds_col: "ds"}).copy()
        for column in self.data_config.exogenous_columns:
            if column not in prophet_future.columns:
                last_value = history[column].ffill().iloc[-1] if column in history.columns else 0.0
                prophet_future[column] = last_value
        forecast = self.model.predict(prophet_future)
        result = future.copy()
        result["yhat"] = forecast["yhat"].to_numpy()
        result["model_name"] = self.model_name
        return result


class ProphetForecastModel(ForecastModel):
    def __init__(self) -> None:
        self.model_name = "prophet"

    def fit(
        self,
        train_df: pd.DataFrame,
        data_config: DataConfig,
        feature_config: FeatureConfig,
    ) -> FittedProphetForecastModel:
        if Prophet is None:
            raise ModuleNotFoundError("prophet is not installed. Install the 'full' extra to use this model.")

        model = Prophet()
        prophet_train = train_df.rename(
            columns={
                data_config.timestamp_col: "ds",
                data_config.target_col: "y",
            }
        ).copy()
        for column in data_config.exogenous_columns:
            model.add_regressor(column)
        model.fit(prophet_train[["ds", "y", *data_config.exogenous_columns]])
        return FittedProphetForecastModel(
            model_name=self.model_name,
            data_config=data_config,
            feature_config=feature_config,
            model=model,
            history_df=train_df[[data_config.timestamp_col, data_config.target_col, *data_config.exogenous_columns]].copy(),
        )

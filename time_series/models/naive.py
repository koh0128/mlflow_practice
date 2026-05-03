from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from time_series.config import DataConfig, FeatureConfig
from time_series.models.base import FittedForecastModel, ForecastModel


def _build_future_index(
    history_df: pd.DataFrame,
    data_config: DataConfig,
    future_df: pd.DataFrame | None,
    horizon: int | None,
    frequency: str | None,
) -> pd.DataFrame:
    ds_col = data_config.timestamp_col
    if future_df is not None and not future_df.empty:
        future = future_df.copy()
        future[ds_col] = pd.to_datetime(future[ds_col])
        return future.reset_index(drop=True)

    if horizon is None:
        raise ValueError("Either future_df or horizon must be provided.")

    freq = frequency or data_config.frequency
    start = pd.to_datetime(history_df[ds_col]).max() + pd.tseries.frequencies.to_offset(freq)
    ds_values = pd.date_range(start=start, periods=horizon, freq=freq)
    return pd.DataFrame({ds_col: ds_values})


@dataclass
class FittedNaiveForecastModel(FittedForecastModel):
    strategy: str = "last"
    value: float = 0.0
    history_df: pd.DataFrame | None = None

    def predict(
        self,
        *,
        context_df: pd.DataFrame | None = None,
        future_df: pd.DataFrame | None = None,
        horizon: int | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        history = context_df.copy() if context_df is not None else (self.history_df.copy() if self.history_df is not None else None)
        if history is None or history.empty:
            raise ValueError("Naive model requires context or stored history.")
        future = _build_future_index(history, self.data_config, future_df, horizon, frequency)
        future["yhat"] = self.value
        future["model_name"] = self.model_name
        return future


class NaiveForecastModel(ForecastModel):
    def __init__(self, strategy: str = "last") -> None:
        self.strategy = strategy
        self.model_name = f"baseline_{strategy}"

    def fit(
        self,
        train_df: pd.DataFrame,
        data_config: DataConfig,
        feature_config: FeatureConfig,
    ) -> FittedNaiveForecastModel:
        target = train_df[data_config.target_col]
        if self.strategy == "last":
            value = float(target.iloc[-1])
        elif self.strategy == "mean_7":
            value = float(target.tail(7).mean())
        else:
            raise ValueError(f"Unsupported strategy: {self.strategy}")

        return FittedNaiveForecastModel(
            model_name=self.model_name,
            data_config=data_config,
            feature_config=feature_config,
            strategy=self.strategy,
            value=value,
            history_df=train_df[[data_config.timestamp_col, data_config.target_col, *data_config.exogenous_columns]].copy(),
        )

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from time_series.config import DataConfig, FeatureConfig
from time_series.features import build_feature_frame, feature_columns, training_matrix
from time_series.models.base import FittedForecastModel, ForecastModel
from time_series.models.naive import _build_future_index


ESTIMATOR_FACTORIES = {
    "linear_regression": lambda: LinearRegression(),
    "random_forest": lambda: RandomForestRegressor(n_estimators=200, random_state=42),
}


@dataclass
class FittedRegressionForecastModel(FittedForecastModel):
    estimator: object | None = None
    history_df: pd.DataFrame | None = None
    columns: list[str] | None = None

    def predict(
        self,
        *,
        context_df: pd.DataFrame | None = None,
        future_df: pd.DataFrame | None = None,
        horizon: int | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        if self.estimator is None:
            raise ValueError("Estimator has not been fitted.")

        history = (
            context_df.copy()
            if context_df is not None and not context_df.empty
            else (self.history_df.copy() if self.history_df is not None else None)
        )
        if history is None or history.empty:
            raise ValueError("Regression model requires context or stored history.")

        ds_col = self.data_config.timestamp_col
        y_col = self.data_config.target_col
        future = _build_future_index(history, self.data_config, future_df, horizon, frequency)
        for column in self.data_config.exogenous_columns:
            if column not in future.columns:
                last_value = history[column].ffill().iloc[-1] if column in history.columns else 0.0
                future[column] = last_value

        working = history.copy()
        predictions: list[dict[str, object]] = []
        cols = self.columns or feature_columns(self.data_config, self.feature_config)

        for row in future.to_dict(orient="records"):
            next_row = pd.DataFrame([row])
            if y_col not in next_row.columns:
                next_row[y_col] = pd.NA
            combined = pd.concat([working, next_row], ignore_index=True)
            feature_df = build_feature_frame(combined, self.data_config, self.feature_config)
            last_row = feature_df.iloc[[-1]].copy()
            last_row[cols] = last_row[cols].ffill(axis=0).fillna(0.0)
            yhat = float(self.estimator.predict(last_row[cols])[0])
            produced = row.copy()
            produced["yhat"] = yhat
            produced["model_name"] = self.model_name
            predictions.append(produced)
            next_row[y_col] = yhat
            working = pd.concat([working, next_row], ignore_index=True)

        result = pd.DataFrame(predictions)
        result[ds_col] = pd.to_datetime(result[ds_col])
        return result


class RegressionForecastModel(ForecastModel):
    def __init__(self, model_name: str) -> None:
        if model_name not in ESTIMATOR_FACTORIES:
            raise ValueError(f"Unsupported regression model: {model_name}")
        self.model_name = model_name
        self.estimator_factory = ESTIMATOR_FACTORIES[model_name]

    def fit(
        self,
        train_df: pd.DataFrame,
        data_config: DataConfig,
        feature_config: FeatureConfig,
    ) -> FittedRegressionForecastModel:
        x, y, _ = training_matrix(train_df, data_config, feature_config)
        estimator = clone(self.estimator_factory())
        estimator.fit(x, y)
        return FittedRegressionForecastModel(
            model_name=self.model_name,
            data_config=data_config,
            feature_config=feature_config,
            estimator=estimator,
            history_df=train_df[[data_config.timestamp_col, data_config.target_col, *data_config.exogenous_columns]].copy(),
            columns=feature_columns(data_config, feature_config),
        )

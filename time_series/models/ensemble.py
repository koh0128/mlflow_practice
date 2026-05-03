from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from time_series.config import DataConfig, FeatureConfig
from time_series.models.base import FittedForecastModel


@dataclass
class EnsembleForecastModel(FittedForecastModel):
    fitted_models: list[FittedForecastModel] | None = None
    weights: list[float] | None = None

    def predict(
        self,
        *,
        context_df: pd.DataFrame | None = None,
        future_df: pd.DataFrame | None = None,
        horizon: int | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        if not self.fitted_models:
            raise ValueError("Ensemble requires fitted models.")
        weights = self.weights or [1.0 / len(self.fitted_models)] * len(self.fitted_models)
        base_frames = [
            fitted.predict(
                context_df=context_df,
                future_df=future_df,
                horizon=horizon,
                frequency=frequency,
            )
            for fitted in self.fitted_models
        ]
        combined = base_frames[0][[self.data_config.timestamp_col]].copy()
        combined["yhat"] = 0.0
        for weight, frame in zip(weights, base_frames, strict=True):
            combined["yhat"] += frame["yhat"].to_numpy() * weight
        combined["model_name"] = self.model_name
        return combined


def equal_weights(count: int) -> list[float]:
    return list(np.repeat(1.0 / count, count))


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from time_series.config import DataConfig, FeatureConfig


@dataclass
class FittedForecastModel:
    model_name: str
    data_config: DataConfig
    feature_config: FeatureConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(
        self,
        *,
        context_df: pd.DataFrame | None = None,
        future_df: pd.DataFrame | None = None,
        horizon: int | None = None,
        frequency: str | None = None,
    ) -> pd.DataFrame:
        raise NotImplementedError


class ForecastModel:
    model_name: str

    def fit(
        self,
        train_df: pd.DataFrame,
        data_config: DataConfig,
        feature_config: FeatureConfig,
    ) -> FittedForecastModel:
        raise NotImplementedError


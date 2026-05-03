from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    path: str
    timestamp_col: str = "ds"
    target_col: str = "y"
    series_id_col: str | None = None
    exogenous_columns: list[str] = field(default_factory=list)
    frequency: str = "D"


@dataclass
class FeatureConfig:
    lags: list[int] = field(default_factory=lambda: [1, 7, 14])
    rolling_windows: list[int] = field(default_factory=lambda: [7, 14])
    add_day_of_week: bool = True
    add_day_of_month: bool = True
    add_month: bool = True
    fill_missing_exogenous: bool = True


@dataclass
class TrainingConfig:
    horizon: int = 14
    experiment_name: str = "demand-forecast-demo"
    tracking_uri: str = "file:./mlruns"
    models: list[str] = field(
        default_factory=lambda: ["baseline", "linear_regression", "random_forest", "prophet"]
    )
    primary_metric: str = "mae"
    run_name_prefix: str = "demand"
    register_best_model: bool = False
    registered_model_name: str | None = None
    output_dir: str = "artifacts/train"


@dataclass
class PredictConfig:
    model_uri: str
    input_path: str
    output_path: str = "artifacts/predict/predictions.csv"
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "demand-forecast-inference"
    horizon: int | None = None
    frequency: str = "D"
    log_to_mlflow: bool = False
    run_name: str = "predict"


@dataclass
class TrainJobConfig:
    data: DataConfig
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


@dataclass
class PredictJobConfig:
    predict: PredictConfig


def _coerce_dataclass(data: dict[str, Any], cls: type[Any]) -> Any:
    values: dict[str, Any] = {}
    for item in fields(cls):
        raw_value = data.get(item.name)
        if raw_value is None:
            continue
        if is_dataclass(item.type):
            values[item.name] = _coerce_dataclass(raw_value, item.type)
            continue
        if hasattr(item.type, "__dataclass_fields__"):
            values[item.name] = _coerce_dataclass(raw_value, item.type)
            continue
        values[item.name] = raw_value
    return cls(**values)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_train_config(path: str | Path) -> TrainJobConfig:
    raw = load_yaml(path)
    return TrainJobConfig(
        data=_coerce_dataclass(raw["data"], DataConfig),
        feature=_coerce_dataclass(raw.get("feature", {}), FeatureConfig),
        training=_coerce_dataclass(raw.get("training", {}), TrainingConfig),
    )


def load_predict_config(path: str | Path) -> PredictJobConfig:
    raw = load_yaml(path)
    return PredictJobConfig(
        predict=_coerce_dataclass(raw["predict"], PredictConfig),
    )


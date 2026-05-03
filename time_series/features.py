from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from time_series.config import DataConfig, FeatureConfig


def build_feature_frame(df: pd.DataFrame, data_config: DataConfig, feature_config: FeatureConfig) -> pd.DataFrame:
    work = df.copy()
    ds_col = data_config.timestamp_col
    y_col = data_config.target_col
    group_key = data_config.series_id_col

    if group_key and group_key in work.columns:
        grouped = work.groupby(group_key, group_keys=False, sort=False)
    else:
        grouped = [(None, work)]

    parts: list[pd.DataFrame] = []
    for _, group in grouped:
        local = group.sort_values(ds_col).copy()
        local["_day_of_week"] = local[ds_col].dt.dayofweek if feature_config.add_day_of_week else 0
        local["_day_of_month"] = local[ds_col].dt.day if feature_config.add_day_of_month else 0
        local["_month"] = local[ds_col].dt.month if feature_config.add_month else 0
        for lag in feature_config.lags:
            local[f"_lag_{lag}"] = local[y_col].shift(lag)
        for window in feature_config.rolling_windows:
            local[f"_rolling_mean_{window}"] = local[y_col].shift(1).rolling(window).mean()
        if feature_config.fill_missing_exogenous:
            for column in data_config.exogenous_columns:
                if column in local.columns:
                    local[column] = local[column].ffill().bfill().fillna(0.0)
        parts.append(local)

    feature_df = pd.concat(parts).reset_index(drop=True)
    return feature_df


def feature_columns(data_config: DataConfig, feature_config: FeatureConfig) -> list[str]:
    columns: list[str] = []
    if feature_config.add_day_of_week:
        columns.append("_day_of_week")
    if feature_config.add_day_of_month:
        columns.append("_day_of_month")
    if feature_config.add_month:
        columns.append("_month")
    columns.extend([f"_lag_{lag}" for lag in feature_config.lags])
    columns.extend([f"_rolling_mean_{window}" for window in feature_config.rolling_windows])
    columns.extend(data_config.exogenous_columns)
    return columns


def training_matrix(
    df: pd.DataFrame,
    data_config: DataConfig,
    feature_config: FeatureConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    feature_df = build_feature_frame(df, data_config, feature_config)
    cols = feature_columns(data_config, feature_config)
    train_df = feature_df.dropna(subset=cols + [data_config.target_col]).reset_index(drop=True)
    x = train_df[cols]
    y = train_df[data_config.target_col]
    return x, y, train_df


def feature_config_dict(config: FeatureConfig) -> dict[str, object]:
    return asdict(config)


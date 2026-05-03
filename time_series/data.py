from __future__ import annotations

from pathlib import Path

import pandas as pd

from time_series.config import DataConfig


def load_timeseries_frame(
    config: DataConfig,
    *,
    allow_missing_target: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(Path(config.path))
    df[config.timestamp_col] = pd.to_datetime(df[config.timestamp_col])
    if not allow_missing_target:
        df = df.dropna(subset=[config.target_col]).copy()
    if config.target_col in df.columns:
        df[config.target_col] = pd.to_numeric(df[config.target_col], errors="coerce")

    for column in config.exogenous_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    sort_columns = [config.timestamp_col]
    if config.series_id_col and config.series_id_col in df.columns:
        sort_columns.insert(0, config.series_id_col)

    return df.sort_values(sort_columns).reset_index(drop=True)


def infer_exogenous_columns(df: pd.DataFrame, config: DataConfig) -> DataConfig:
    if config.exogenous_columns:
        return config
    reserved = {config.timestamp_col, config.target_col}
    if config.series_id_col:
        reserved.add(config.series_id_col)
    config.exogenous_columns = [column for column in df.columns if column not in reserved]
    return config


def train_valid_split(df: pd.DataFrame, config: DataConfig, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if len(df) <= horizon:
        raise ValueError("Not enough rows for the requested horizon.")

    if config.series_id_col and config.series_id_col in df.columns:
        train_parts: list[pd.DataFrame] = []
        valid_parts: list[pd.DataFrame] = []
        for _, group in df.groupby(config.series_id_col, sort=False):
            if len(group) <= horizon:
                raise ValueError("Each series needs more rows than the horizon.")
            train_parts.append(group.iloc[:-horizon])
            valid_parts.append(group.iloc[-horizon:])
        train_df = pd.concat(train_parts).reset_index(drop=True)
        valid_df = pd.concat(valid_parts).reset_index(drop=True)
        return train_df, valid_df

    return df.iloc[:-horizon].reset_index(drop=True), df.iloc[-horizon:].reset_index(drop=True)


from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from time_series.config import TrainJobConfig
from time_series.data import infer_exogenous_columns, load_timeseries_frame, train_valid_split
from time_series.evaluation import compute_metrics, merge_actual_and_prediction
from time_series.models import EnsembleForecastModel, NaiveForecastModel, ProphetForecastModel, RegressionForecastModel
from time_series.models.base import FittedForecastModel, ForecastModel
from time_series.models.ensemble import equal_weights
from time_series.tracking import configure_tracking, ensure_mlflow, log_dataframe_artifact, log_fitted_model, log_text_dict


def available_models(model_names: list[str]) -> list[ForecastModel]:
    resolved: list[ForecastModel] = []
    for name in model_names:
        if name == "baseline":
            resolved.append(NaiveForecastModel(strategy="last"))
        elif name in {"linear_regression", "random_forest"}:
            resolved.append(RegressionForecastModel(name))
        elif name == "prophet":
            resolved.append(ProphetForecastModel())
        else:
            raise ValueError(f"Unsupported model name: {name}")
    return resolved


def evaluate_model(
    fitted_model: FittedForecastModel,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    future_df = valid_df.copy()
    future_df[fitted_model.data_config.target_col] = pd.NA
    prediction_df = fitted_model.predict(context_df=train_df, future_df=future_df)
    merged = merge_actual_and_prediction(
        actual_df=valid_df,
        prediction_df=prediction_df,
        ds_col=fitted_model.data_config.timestamp_col,
        y_col=fitted_model.data_config.target_col,
        model_name=fitted_model.model_name,
    )
    metrics = compute_metrics(merged[fitted_model.data_config.target_col], merged["yhat"])
    return merged, metrics


def train_from_config(config: TrainJobConfig) -> dict[str, Any]:
    mlflow = configure_tracking(config.training.tracking_uri, config.training.experiment_name)
    raw_df = load_timeseries_frame(config.data)
    config.data = infer_exogenous_columns(raw_df, config.data)
    train_df, valid_df = train_valid_split(raw_df, config.data, config.training.horizon)
    Path(config.training.output_dir).mkdir(parents=True, exist_ok=True)

    leaderboard: list[dict[str, Any]] = []
    fitted_models: list[FittedForecastModel] = []

    for model in available_models(config.training.models):
        with mlflow.start_run(run_name=f"{config.training.run_name_prefix}-{model.model_name}") as run:
            mlflow.log_params(
                {
                    "model_name": model.model_name,
                    "horizon": config.training.horizon,
                    "timestamp_col": config.data.timestamp_col,
                    "target_col": config.data.target_col,
                    "exogenous_columns": ",".join(config.data.exogenous_columns),
                }
            )
            log_text_dict("config.json", {"data": asdict(config.data), "feature": asdict(config.feature), "training": asdict(config.training)})
            try:
                fitted_model = model.fit(train_df, config.data, config.feature)
                merged, metrics = evaluate_model(fitted_model, train_df, valid_df)
                mlflow.log_metrics(metrics)
                log_dataframe_artifact(merged, f"predictions/{model.model_name}.csv")
                model_uri = log_fitted_model(fitted_model)

                leaderboard.append(
                    {
                        "model_name": model.model_name,
                        "run_id": run.info.run_id,
                        "model_uri": model_uri,
                        "status": "success",
                        **metrics,
                    }
                )
                fitted_models.append(fitted_model)
            except Exception as exc:
                mlflow.set_tag("status", "failed")
                log_text_dict("error.json", {"model_name": model.model_name, "error": str(exc)})
                leaderboard.append(
                    {
                        "model_name": model.model_name,
                        "run_id": run.info.run_id,
                        "model_uri": "",
                        "status": "failed",
                        "mae": float("inf"),
                        "rmse": float("inf"),
                        "mape": float("inf"),
                    }
                )

    if len(fitted_models) >= 2:
        ensemble_model = EnsembleForecastModel(
            model_name="ensemble_average",
            data_config=config.data,
            feature_config=config.feature,
            fitted_models=fitted_models,
            weights=equal_weights(len(fitted_models)),
        )
        with mlflow.start_run(run_name=f"{config.training.run_name_prefix}-ensemble") as run:
            mlflow.log_params({"model_name": ensemble_model.model_name, "members": ",".join([model.model_name for model in fitted_models])})
            merged, metrics = evaluate_model(ensemble_model, train_df, valid_df)
            mlflow.log_metrics(metrics)
            log_dataframe_artifact(merged, "predictions/ensemble_average.csv")
            model_uri = log_fitted_model(ensemble_model)
            leaderboard.append(
                {
                    "model_name": ensemble_model.model_name,
                    "run_id": run.info.run_id,
                    "model_uri": model_uri,
                    **metrics,
                }
            )
            fitted_models.append(ensemble_model)

    if not fitted_models:
        raise RuntimeError("No model completed successfully. Check MLflow artifacts for model errors.")

    leaderboard_df = pd.DataFrame(leaderboard).sort_values(config.training.primary_metric).reset_index(drop=True)
    summary_path = Path(config.training.output_dir, "leaderboard.csv")
    leaderboard_df.to_csv(summary_path, index=False)

    best_row = leaderboard_df.iloc[0].to_dict()
    if config.training.register_best_model:
        if not config.training.registered_model_name:
            raise ValueError("registered_model_name is required when register_best_model is true.")
        ensure_mlflow().register_model(best_row["model_uri"], config.training.registered_model_name)

    return {
        "leaderboard": leaderboard_df,
        "best_model_name": best_row["model_name"],
        "best_model_uri": best_row["model_uri"],
        "leaderboard_path": str(summary_path),
    }

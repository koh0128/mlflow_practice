from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from time_series.models.base import FittedForecastModel

try:
    import mlflow
except ModuleNotFoundError:  # pragma: no cover - depends on environment
    mlflow = None


class TimeSeriesPythonModel(mlflow.pyfunc.PythonModel if mlflow is not None else object):
    def load_context(self, context: Any) -> None:
        with Path(context.artifacts["bundle"]).open("rb") as handle:
            self._fitted_model = pickle.load(handle)

    def predict(self, context: Any, model_input: pd.DataFrame) -> pd.DataFrame:
        input_df = model_input.copy()
        horizon = None
        frequency = None
        if "__horizon__" in input_df.columns:
            series = input_df["__horizon__"].dropna()
            horizon = int(series.iloc[0]) if not series.empty else None
            input_df = input_df.drop(columns=["__horizon__"])
        if "__freq__" in input_df.columns:
            series = input_df["__freq__"].dropna()
            frequency = str(series.iloc[0]) if not series.empty else None
            input_df = input_df.drop(columns=["__freq__"])

        y_col = self._fitted_model.data_config.target_col
        context_df = None
        future_df = None
        if y_col in input_df.columns:
            context_df = input_df[input_df[y_col].notna()].copy()
            future_df = input_df[input_df[y_col].isna()].copy()
            if context_df.empty:
                context_df = None
            if future_df.empty:
                future_df = None
        elif not input_df.empty:
            future_df = input_df

        return self._fitted_model.predict(
            context_df=context_df,
            future_df=future_df,
            horizon=horizon,
            frequency=frequency,
        )


def ensure_mlflow():
    if mlflow is None:  # pragma: no cover - depends on environment
        raise ModuleNotFoundError("mlflow is not installed. Install project dependencies first.")
    return mlflow


def configure_tracking(tracking_uri: str, experiment_name: str):
    mlflow = ensure_mlflow()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return mlflow


def log_text_dict(filename: str, payload: dict[str, Any]) -> None:
    mlflow = ensure_mlflow()
    mlflow.log_text(json.dumps(payload, indent=2, default=str), filename)


def log_dataframe_artifact(df: pd.DataFrame, artifact_file: str) -> None:
    mlflow = ensure_mlflow()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir, artifact_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        artifact_path = None if path.parent == Path(tmpdir) else str(path.parent.relative_to(tmpdir))
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_fitted_model(fitted_model: FittedForecastModel, artifact_path: str = "model") -> str:
    mlflow_lib = ensure_mlflow()
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir, "bundle.pkl")
        with bundle_path.open("wb") as handle:
            pickle.dump(fitted_model, handle)

        model_info = mlflow_lib.pyfunc.log_model(
            artifact_path=artifact_path,
            python_model=TimeSeriesPythonModel(),
            artifacts={"bundle": str(bundle_path)},
            code_paths=["time_series"],
        )
    return model_info.model_uri

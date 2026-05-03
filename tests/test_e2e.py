from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("pandas")
pytest.importorskip("yaml")
pytest.importorskip("sklearn")

from time_series.config import load_predict_config, load_train_config
from time_series.inference import predict_from_config
from time_series.training import train_from_config


def test_train_then_predict_without_retraining(tmp_path: Path):
    train_config_path = tmp_path / "train.yaml"
    train_config_path.write_text(
        """
data:
  path: time_series/data/sample_demand.csv
  timestamp_col: ds
  target_col: y
  exogenous_columns: [promo, temperature]
  frequency: D
feature:
  lags: [1, 7]
  rolling_windows: [7]
training:
  horizon: 7
  experiment_name: test-demand-demo
  tracking_uri: file:./mlruns
  models: [baseline, linear_regression]
  primary_metric: mae
  run_name_prefix: test-demand
  register_best_model: false
  output_dir: artifacts/test-train
""".strip(),
        encoding="utf-8",
    )

    train_result = train_from_config(load_train_config(train_config_path))
    assert train_result["best_model_uri"].startswith("runs:/")

    predict_config_path = tmp_path / "predict.yaml"
    predict_config_path.write_text(
        f"""
predict:
  model_uri: {train_result["best_model_uri"]}
  input_path: time_series/data/sample_demand_inference.csv
  output_path: {tmp_path / "predictions.csv"}
  tracking_uri: file:./mlruns
  experiment_name: test-demand-inference
  horizon: 14
  frequency: D
  log_to_mlflow: false
  run_name: predict
""".strip(),
        encoding="utf-8",
    )

    prediction_df = predict_from_config(load_predict_config(predict_config_path))
    assert not prediction_df.empty
    assert "yhat" in prediction_df.columns
    assert (tmp_path / "predictions.csv").exists()

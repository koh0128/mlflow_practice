from __future__ import annotations

from pathlib import Path

from time_series.config import DataConfig, PredictJobConfig
from time_series.data import infer_exogenous_columns, load_timeseries_frame
from time_series.tracking import configure_tracking, log_dataframe_artifact


def predict_from_config(config: PredictJobConfig):
    mlflow = configure_tracking(config.predict.tracking_uri, config.predict.experiment_name)
    input_config = DataConfig(
        path=config.predict.input_path,
        timestamp_col="ds",
        target_col="y",
        frequency=config.predict.frequency,
    )
    frame = load_timeseries_frame(input_config, allow_missing_target=True)
    input_config = infer_exogenous_columns(frame, input_config)
    if config.predict.horizon is not None:
        frame["__horizon__"] = config.predict.horizon
    frame["__freq__"] = config.predict.frequency

    model = mlflow.pyfunc.load_model(config.predict.model_uri)
    prediction_df = model.predict(frame)

    output_path = Path(config.predict.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(output_path, index=False)

    if config.predict.log_to_mlflow:
        with mlflow.start_run(run_name=config.predict.run_name):
            mlflow.log_param("model_uri", config.predict.model_uri)
            mlflow.log_param("horizon", config.predict.horizon)
            log_dataframe_artifact(prediction_df, output_path.name)

    return prediction_df

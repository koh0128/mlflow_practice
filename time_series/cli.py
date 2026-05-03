from __future__ import annotations

import argparse

from time_series.config import load_predict_config, load_train_config
from time_series.inference import predict_from_config
from time_series.training import train_from_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Time-series MLflow demo CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate forecasting models")
    train_parser.add_argument("--config", required=True, help="Path to training YAML config")

    predict_parser = subparsers.add_parser("predict", help="Load a stored MLflow model and forecast without retraining")
    predict_parser.add_argument("--config", required=True, help="Path to prediction YAML config")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        result = train_from_config(load_train_config(args.config))
        print(f"Best model: {result['best_model_name']}")
        print(f"Model URI: {result['best_model_uri']}")
        print(f"Leaderboard: {result['leaderboard_path']}")
        return

    if args.command == "predict":
        prediction_df = predict_from_config(load_predict_config(args.config))
        print(f"Saved {len(prediction_df)} predictions.")
        return

    parser.error(f"Unsupported command: {args.command}")


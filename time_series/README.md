# Time Series MLflow Demo

需要予測を題材にした、MLflow連携ありの時系列予測デモです。  
複数モデルの比較、アンサンブル、モデル保存後の**再学習なし推論**までを一通り試せます。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`prophet` のビルドで詰まる環境では、`requirements.txt` から `prophet` を外し、  
`time_series/configs/train.yaml` からも `prophet` をモデル一覧から外してください。

## 学習

```bash
ts-demo train --config time_series/configs/train.yaml
```

出力:
- `artifacts/train/leaderboard.csv`
- `mlruns/` 以下の MLflow run
- 各 run の予測CSV / 評価メトリクス / 保存済みモデル

## MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns
```

## 再学習なし推論

1. 学習結果の `run_id` を控える
2. `time_series/configs/predict.yaml` の `model_uri` を `runs:/<run_id>/model` に更新
3. 以下を実行

```bash
ts-demo predict --config time_series/configs/predict.yaml
```

サンプル入力 `time_series/data/sample_demand_inference.csv` は、
- 前半: 実績履歴
- 後半: `y` 空欄の将来行

という形です。保存済みモデルはこれを読んで将来分を予測します。

## 構成

- `time_series/training.py`: 学習・評価・MLflow記録
- `time_series/inference.py`: 保存済みモデルを使った推論
- `time_series/models/`: ベースライン / 回帰 / Prophet / アンサンブル
- `tests/`: 単体テストと最小E2E

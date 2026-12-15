"""Create and verify the final protocol manifest before test outcomes are read."""

import importlib.metadata
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.final.training import FAMILIES

SOURCE = "c89c9f263ca40094ad2db583c125720018ffdcd7a8f71f2dfc4f5321ae870eed"
SOURCE_SHA = "50f3cfd3943dd44a8c90e434db56e535b5a1b27e5704326631943c57aff433c5"


def code_files(root):
    paths = [
        *sorted((root / "src").rglob("*.py")),
        *sorted((root / "marketdata").glob("*.py")),
        root / "research/training.py",
        root / "configs/research.toml",
        root / "configs/features.toml",
        root / "configs/eda.toml",
        root / "docs/research-protocol.md",
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    return {str(path.relative_to(root)).replace("\\", "/"): digest(path) for path in paths}


def freeze(root: Path = ROOT):
    root = Path(root)
    final = root / "data/final"
    source = root / "data/snapshots" / SOURCE / "bars.parquet"
    if digest(source) != SOURCE_SHA:
        raise ValueError("Original snapshot hash mismatch")
    training_path = final / "training.json"
    configs = json.loads(training_path.read_text())
    if len(configs) != 48:
        raise ValueError("Expected eight models per stock and horizon")
    artifacts = {key: digest(final / "models" / item["file"]) for key, item in configs.items()}
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "pandas",
            "scikit-learn",
            "xgboost",
            "lightgbm",
            "torch",
            "duckdb",
            "pyarrow",
            "exchange-calendars",
            "mlflow",
            "optuna",
            "sqlalchemy",
            "joblib",
            "scipy",
        )
    }
    validation = pd.read_parquet(root / "data/baselines/validation_forecasts.parquet")
    validation = validation[(validation.model == "zero") & (validation.horizon == 1)]
    if validation.maturity.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Validation reference contains held-out outcomes")
    thresholds = validation.groupby("ticker").volatility_20.quantile(0.8).to_dict()
    manifest = {
        "schema_version": 1,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "snapshot": SOURCE,
        "snapshot_sha256": SOURCE_SHA,
        "code_sha256": code_files(root),
        "training_json_sha256": digest(training_path),
        "artifacts_sha256": artifacts,
        "models": configs,
        "families": FAMILIES,
        "features_sha256": digest(root / "data/baselines/features.json"),
        "boundaries": {
            "initial_training": ["2016-01-01", "2021-12-31"],
            "validation": ["2022-01-01", "2024-12-31"],
            "test": ["2025-01-01", "2025-12-31"],
            "first_forecast_origin": "2025-01-02",
        },
        "horizons": [1, 5, 20],
        "target": "ln(adjusted_close[t+h]/adjusted_close[t])",
        "forecast_cutoff": "08:00 America/New_York next session",
        "retraining": "single fit before 2025 with maturity strictly before first test origin",
        "lstm_epoch_policy": "purged 2024 inner MAE early stopping then refit all pre-2025",
        "lstm_configuration": {
            "lookback": 30,
            "layers": 1,
            "hidden_size": 32,
            "dropout": 0.1,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 64,
            "gradient_clip": 1.0,
            "max_epochs": 30,
            "patience": 5,
            "loss": "MSE on training-standardized cumulative log returns",
        },
        "original_boosting_shared": {
            "row_fraction": 0.8,
            "column_fraction": 0.8,
            "l1": 0.0,
            "l2": 10.0,
            "xgboost_min_child_weight": 10,
            "lightgbm_min_child_samples": 40,
            "random_seed": 42,
            "threads": 1,
        },
        "selection_policy": "historical mean has highest mean validation relative improvement; "
        "zero is the simplest computational baseline",
        "price_basis": "frozen vendor adjusted close, SPY 2016/2018 correction; retrospective",
        "metrics": [
            "return_mae",
            "return_rmse",
            "price_mae",
            "price_rmse",
            "directional_accuracy",
            "relative_mae_improvement",
        ],
        "aggregation": "equal average across two stocks and three horizons",
        "volatility_regime": {
            "threshold": "80th percentile of 2022-2024 origin volatility",
            "per_ticker": thresholds,
        },
        "bootstrap": {
            "method": "paired circular moving blocks",
            "lengths": [20, 60],
            "replicates": 2000,
            "seed": 42,
            "confidence": 0.95,
        },
        "seed": 42,
        "python": platform.python_version(),
        "packages": versions,
    }
    path = final / "manifest.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    return path


def verify(root: Path = ROOT):
    root = Path(root)
    final = root / "data/final"
    manifest = json.loads((final / "manifest.json").read_text())
    if platform.python_version() != manifest["python"]:
        raise ValueError("Python version differs from freeze")
    if any(importlib.metadata.version(k) != v for k, v in manifest["packages"].items()):
        raise ValueError("Installed package versions differ from freeze")
    if digest(root / "data/snapshots" / SOURCE / "bars.parquet") != manifest["snapshot_sha256"]:
        raise ValueError("Snapshot differs from freeze")
    if code_files(root) != manifest["code_sha256"]:
        raise ValueError("Evaluation code or configuration differs from freeze")
    if digest(final / "training.json") != manifest["training_json_sha256"]:
        raise ValueError("Training metadata differs from freeze")
    if digest(root / "data/baselines/features.json") != manifest["features_sha256"]:
        raise ValueError("Feature ordering differs from freeze")
    for key, expected in manifest["artifacts_sha256"].items():
        if digest(final / "models" / manifest["models"][key]["file"]) != expected:
            raise ValueError(f"Model artifact {key} differs from freeze")
    return manifest


if __name__ == "__main__":
    print(freeze())

"""Record frozen forecasts in MLflow without rerunning the holdout."""

import json
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT
from src.final.freeze import verify


def track(root: Path = ROOT):
    root = Path(root)
    final = root / "data/final"
    manifest = verify(root)
    if (final / "test_complete").exists():
        raise ValueError("Final evaluation is already complete")
    ready = json.loads((final / "forecast_ready").read_text())
    for name, expected in ready.items():
        if digest(final / name) != expected:
            raise ValueError("Saved holdout output failed its hash check")
    forecasts = pd.read_parquet(final / "test_forecasts.parquet")
    scores = pd.read_parquet(final / "test_metrics.parquet")
    base = root / "data/baselines"
    mlflow.set_tracking_uri("sqlite:///" + (base / "tracking.db").as_posix())
    name = "frozen-final-evaluation"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(base / "mlflow-artifacts").as_uri())
    mlflow.set_experiment(name)
    client = mlflow.tracking.MlflowClient()
    experiment = mlflow.get_experiment_by_name(name)
    completed = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"params.manifest_sha256 = '{digest(final / 'manifest.json')}'",
    )
    existing = {run.info.run_name for run in completed if run.info.status == "FINISHED"}
    for row in scores.to_dict("records"):
        key = f"{row['model']}_{row['ticker']}_{row['horizon']}"
        if "final-" + key in existing:
            continue
        with mlflow.start_run(run_name="final-" + key):
            mlflow.log_params(
                {
                    "snapshot": manifest["snapshot"],
                    "model": row["model"],
                    "ticker": row["ticker"],
                    "horizon": row["horizon"],
                    "manifest_sha256": digest(final / "manifest.json"),
                    "model_sha256": manifest["artifacts_sha256"][key],
                    "configuration": json.dumps(manifest["models"][key]["parameters"]),
                }
            )
            mlflow.log_metrics(
                {k: v for k, v in row.items() if k not in ("model", "ticker", "horizon")}
            )
            mlflow.log_artifact(str(final / "manifest.json"))
            mlflow.log_artifact(str(final / "models" / manifest["models"][key]["file"]))
            subset = forecasts[
                (forecasts.model == row["model"])
                & (forecasts.ticker == row["ticker"])
                & (forecasts.horizon == row["horizon"])
            ]
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "forecasts.parquet"
                subset.to_parquet(file, index=False)
                mlflow.log_artifact(str(file))
    atomic_write(final / "test_complete", digest(final / "test_forecasts.parquet").encode())


if __name__ == "__main__":
    track()

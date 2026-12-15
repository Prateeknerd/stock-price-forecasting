"""Track post-evaluation intervals and explanations in the existing MLflow store."""

import json
from pathlib import Path

import mlflow
import pandas as pd

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.uncertainty.calibration import verify_calibration
from src.uncertainty.report import metrics_for


def track(root: Path = ROOT):
    root = Path(root)
    spec = verify_calibration(root)
    unc = root / "data/uncertainty"
    if (unc / "supplementary_complete").read_text().strip() != digest(
        unc / "supplementary_intervals.parquet"
    ):
        raise ValueError("Supplementary output changed")
    data = pd.concat(
        [
            pd.read_parquet(unc / "validation_intervals.parquet"),
            pd.read_parquet(unc / "supplementary_intervals.parquet"),
        ],
        ignore_index=True,
    )
    scored = metrics_for(data)
    exp = root / "data/explainability"
    metadata = json.loads((exp / "metadata.json").read_text())
    base = root / "data/baselines"
    mlflow.set_tracking_uri("sqlite:///" + (base / "tracking.db").as_posix())
    name = "uncertainty-and-explainability"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(base / "mlflow-artifacts").as_uri())
    mlflow.set_experiment(name)
    for (ticker, horizon, model), group in scored.groupby(["ticker", "horizon", "model"]):
        with mlflow.start_run(run_name=f"intervals-{ticker}-{horizon}-{model}"):
            mlflow.log_params(
                {
                    "kind": "intervals",
                    "ticker": ticker,
                    "horizon": horizon,
                    "model": model,
                    "method": spec["method"],
                    "calibration_window": spec["window"],
                    "minimum": spec["minimum"],
                    "calibration_cutoff": spec["cutoff"],
                    "levels": json.dumps(spec["levels"]),
                    "snapshot": spec["snapshot"],
                    "calibration_sha256": spec["calibration_sha256"],
                }
            )
            for (period, level), subset in group.groupby(["period", "level"]):
                suffix = f"{period}_{int(round(level * 100))}"
                mlflow.log_metrics(
                    {
                        f"coverage_{suffix}": float(subset.covered.mean()),
                        f"log_width_{suffix}": float(subset.return_width.mean()),
                        f"price_width_{suffix}": float(subset.price_width.mean()),
                        f"winkler_{suffix}": float(subset.winkler_score.mean()),
                        f"count_{suffix}": len(subset),
                    }
                )
            mlflow.log_artifact(str(unc / "freeze.json"))
            mlflow.log_artifact(str(unc / "calibration.parquet"))
    for item in metadata["models"]:
        with mlflow.start_run(run_name=f"shap-{item['ticker']}-{item['horizon']}-{item['model']}"):
            mlflow.log_params(
                {
                    "kind": "shap",
                    "method": metadata["method"],
                    "sample": metadata["sample"],
                    "background": metadata["background"],
                    "ticker": item["ticker"],
                    "horizon": item["horizon"],
                    "model": item["model"],
                    "snapshot": spec["snapshot"],
                    "model_sha256": item["model_sha256"],
                    "explanation_sha256": digest(exp / "contributions.parquet"),
                }
            )
            mlflow.log_metrics(
                {
                    "duration_seconds": item["duration_seconds"],
                    "observations": item["n"],
                    "max_additivity_error": item["max_additivity_error"],
                }
            )
            mlflow.log_artifact(str(exp / "metadata.json"))


if __name__ == "__main__":
    track()

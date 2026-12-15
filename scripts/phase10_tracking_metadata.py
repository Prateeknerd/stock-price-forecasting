"""Complete provenance in the existing Phase 10 MLflow runs."""

import mlflow
from mlflow.tracking import MlflowClient

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.uncertainty.calibration import verify_calibration
from src.uncertainty.integrity import verify


def main():
    spec = verify_calibration(ROOT)
    manifest = verify(ROOT)
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "data/baselines/tracking.db").as_posix())
    client = MlflowClient()
    experiment = client.get_experiment_by_name("uncertainty-and-explainability")
    if experiment is None:
        raise ValueError("Phase 10 experiment does not exist")
    runs = client.search_runs([experiment.experiment_id])
    matches = [r for r in runs if r.data.params.get("snapshot") == spec["snapshot"]]
    if len(matches) != 60:
        raise ValueError("Expected the 48 interval and 12 SHAP runs for this snapshot")
    for run in matches:
        for key, value in {
            "snapshot_sha256": manifest["snapshot_sha256"],
            "calibration_period": "2022-2024, matured before 2025-01-02",
            "calibration_freeze_sha256": digest(ROOT / "data/uncertainty/freeze.json"),
        }.items():
            client.log_param(run.info.run_id, key, value)
    print(f"Recorded frozen provenance in {len(matches)} runs")


if __name__ == "__main__":
    main()

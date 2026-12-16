"""Phase 9 integrity checks with the locked CPU PyTorch build on Linux."""

import hashlib
import importlib.metadata
import json
import tomllib
from pathlib import Path

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.uncertainty.integrity import MANIFEST_SHA256, prior_file

TEST_FORECASTS_SHA = "718170b0698d95845f401db2a26e233806ae5d20238d296ad5726f945bdec01e"
TEST_METRICS_SHA = "3d9a2202dc6daafe27c47e906f6905c713980ee8b0e2d6808e48a35bc1250d86"


def verify(root: Path = ROOT):
    """Mirror the frozen verifier; permit only the pinned CUDA-to-CPU wheel change."""
    root = Path(root)
    final = root / "data/final"
    if digest(final / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("Frozen Phase 9 manifest has changed")
    manifest = json.loads((final / "manifest.json").read_text())
    for name, expected in manifest["code_sha256"].items():
        actual = (
            hashlib.sha256(prior_file(root, name)).hexdigest()
            if name in {"pyproject.toml", "uv.lock"}
            else digest(root / name)
        )
        if actual != expected:
            raise ValueError(f"Frozen Phase 9 source differs: {name}")
    old = tomllib.loads(prior_file(root, "pyproject.toml").decode())
    with (root / "pyproject.toml").open("rb") as stream:
        new = tomllib.load(stream)
    if (
        old["project"]["requires-python"] != new["project"]["requires-python"]
        or not set(old["project"]["dependencies"]).issubset(new["project"]["dependencies"])
        or old["tool"]["uv"]["sources"] != new["tool"]["uv"]["sources"]
    ):
        raise ValueError("Frozen Python or dependency declarations changed")
    for name, expected in manifest["packages"].items():
        actual = importlib.metadata.version(name)
        cpu_equivalent = name == "torch" and expected == "2.9.1+cu128" and actual == "2.9.1+cpu"
        if actual != expected and not cpu_equivalent:
            raise ValueError(f"Frozen dependency changed: {name}")
    if (
        digest(root / "data/snapshots" / manifest["snapshot"] / "bars.parquet")
        != manifest["snapshot_sha256"]
    ):
        raise ValueError("Frozen source snapshot changed")
    if digest(final / "training.json") != manifest["training_json_sha256"]:
        raise ValueError("Frozen training metadata changed")
    if digest(root / "data/baselines/features.json") != manifest["features_sha256"]:
        raise ValueError("Frozen predictor list changed")
    for key, expected in manifest["artifacts_sha256"].items():
        if digest(final / "models" / manifest["models"][key]["file"]) != expected:
            raise ValueError(f"Frozen model changed: {key}")
    if (final / "test_started").read_text().strip() != MANIFEST_SHA256:
        raise ValueError("Frozen evaluation marker changed")
    ready = json.loads((final / "forecast_ready").read_text())
    for name in ("test_forecasts.parquet", "test_metrics.parquet"):
        if digest(final / name) != ready[name]:
            raise ValueError(f"Frozen evaluation artifact changed: {name}")
    if (
        ready["test_forecasts.parquet"] != TEST_FORECASTS_SHA
        or ready["test_metrics.parquet"] != TEST_METRICS_SHA
    ):
        raise ValueError("Frozen evaluation artifact hash differs")
    if (final / "test_complete").read_text().strip() != digest(final / "test_forecasts.parquet"):
        raise ValueError("Frozen point forecasts changed")
    return manifest

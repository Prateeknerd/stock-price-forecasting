"""Verify the Phase 9 freeze while permitting explicit Phase 10 extensions."""

import hashlib
import importlib.metadata
import json
import subprocess
import tomllib
from pathlib import Path

from marketdata.archive import digest
from marketdata.sample import ROOT

FROZEN_COMMIT = "bdccb2a9400bb93c5a4210917b235be4d6ff431f"
MANIFEST_SHA256 = "717e3aaef037405c56022648729386b9d6460c585c25d76d12e19c6e50e54dd9"


def prior_file(root, name):
    return subprocess.check_output(["git", "show", f"{FROZEN_COMMIT}:{name}"], cwd=root)


def verify(root: Path = ROOT):
    root = Path(root)
    final = root / "data/final"
    path = final / "manifest.json"
    if digest(path) != MANIFEST_SHA256:
        raise ValueError("Frozen Phase 9 manifest has changed")
    manifest = json.loads(path.read_text())
    for name, expected in manifest["code_sha256"].items():
        if name in {"pyproject.toml", "uv.lock"}:
            actual = hashlib.sha256(prior_file(root, name)).hexdigest()
        else:
            actual = digest(root / name)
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
        raise ValueError("Phase 10 changed a frozen Python or dependency declaration")
    for name, version in manifest["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Frozen dependency changed: {name}")
    source = root / "data/snapshots" / manifest["snapshot"] / "bars.parquet"
    if digest(source) != manifest["snapshot_sha256"]:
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
    if (final / "test_complete").read_text().strip() != digest(final / "test_forecasts.parquet"):
        raise ValueError("Frozen point forecasts changed")
    return manifest

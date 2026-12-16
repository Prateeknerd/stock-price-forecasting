"""Synthetic verification for container-only integrity and networking."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from dashboard.api_client import APIClient
from deployment import check_image, verify_cpu


def test_compose_keeps_artifacts_read_only_and_ports_local():
    compose = yaml.safe_load(Path("compose.yaml").read_text())
    api = compose["services"]["api"]
    dashboard = compose["services"]["dashboard"]
    assert api["read_only"] and dashboard["read_only"]
    assert all(
        port.startswith("127.0.0.1:") for service in (api, dashboard) for port in service["ports"]
    )
    assert all(mount["read_only"] for mount in api["volumes"])
    assert {mount["target"] for mount in api["volumes"]} == {"/app/data", "/app/.git"}
    assert dashboard["environment"]["FORECAST_API_URL"] == "http://api:8000"
    assert "volumes" not in dashboard


def test_ci_cache_path_uses_context_available_at_job_scope():
    workflow = yaml.load(Path(".github/workflows/checks.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["test"]
    cache_dir = job["env"]["UV_CACHE_DIR"]
    assert "${{ runner." not in cache_dir
    cache = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/cache@"))
    assert cache["with"]["path"] == cache_dir


def test_image_prerequisites_detect_missing_frozen_document(tmp_path):
    for name in check_image.REQUIRED:
        if name == "docs/research-protocol.md":
            continue
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic")
    with pytest.raises(ValueError, match="research-protocol"):
        check_image.check(tmp_path, "2.9.1+cpu")
    path = tmp_path / "docs/research-protocol.md"
    path.parent.mkdir(parents=True)
    path.write_text("synthetic")
    check_image.check(tmp_path, "2.9.1+cpu")
    with pytest.raises(ValueError, match="CPU PyTorch"):
        check_image.check(tmp_path, "2.9.1+cu128")


def test_container_hostname_is_explicit_and_local_by_default(monkeypatch):
    monkeypatch.delenv("FORECAST_CONTAINER_NETWORK", raising=False)
    with pytest.raises(ValueError):
        APIClient("http://api:8000")
    monkeypatch.setenv("FORECAST_CONTAINER_NETWORK", "1")
    assert APIClient("http://api:8000").base == "http://api:8000"
    with pytest.raises(ValueError):
        APIClient("http://example.com")


def test_cpu_verifier_requires_exact_hashes_and_cpu_wheel(tmp_path, monkeypatch):
    root = tmp_path
    final = root / "data/final"
    (final / "models").mkdir(parents=True)
    (root / "data/baselines").mkdir(parents=True)
    (root / "data/snapshots/synthetic").mkdir(parents=True)
    (root / "data/snapshots/synthetic/bars.parquet").write_bytes(b"snapshot")
    (final / "training.json").write_text("{}")
    (root / "data/baselines/features.json").write_text('["a"]')
    (final / "models/a.joblib").write_bytes(b"model")
    (final / "test_forecasts.parquet").write_bytes(b"forecasts")
    (final / "test_metrics.parquet").write_bytes(b"metrics")
    (final / "test_complete").write_text(verify_cpu.digest(final / "test_forecasts.parquet"))
    monkeypatch.setattr(
        verify_cpu, "TEST_FORECASTS_SHA", verify_cpu.digest(final / "test_forecasts.parquet")
    )
    monkeypatch.setattr(
        verify_cpu, "TEST_METRICS_SHA", verify_cpu.digest(final / "test_metrics.parquet")
    )
    (final / "forecast_ready").write_text(
        json.dumps(
            {
                name: verify_cpu.digest(final / name)
                for name in ("test_forecasts.parquet", "test_metrics.parquet")
            }
        )
    )
    prior = b'[project]\nrequires-python=">=3.13"\ndependencies=["numpy"]\n[tool.uv.sources]\n'
    (root / "pyproject.toml").write_bytes(prior)
    old_lock = b"old lock"
    manifest = {
        "code_sha256": {
            "pyproject.toml": hashlib.sha256(prior).hexdigest(),
            "uv.lock": hashlib.sha256(old_lock).hexdigest(),
        },
        "packages": {"torch": "2.9.1+cu128", "numpy": "2.5.5"},
        "snapshot": "synthetic",
        "snapshot_sha256": verify_cpu.digest(root / "data/snapshots/synthetic/bars.parquet"),
        "training_json_sha256": verify_cpu.digest(final / "training.json"),
        "features_sha256": verify_cpu.digest(root / "data/baselines/features.json"),
        "artifacts_sha256": {"a": verify_cpu.digest(final / "models/a.joblib")},
        "models": {"a": {"file": "a.joblib"}},
    }
    path = final / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(verify_cpu, "MANIFEST_SHA256", verify_cpu.digest(path))
    (final / "test_started").write_text(verify_cpu.MANIFEST_SHA256)
    monkeypatch.setattr(
        verify_cpu, "prior_file", lambda r, n: prior if n == "pyproject.toml" else old_lock
    )
    monkeypatch.setattr(
        verify_cpu.importlib.metadata,
        "version",
        lambda name: {"torch": "2.9.1+cpu", "numpy": "2.5.5"}[name],
    )
    assert verify_cpu.verify(root) == manifest
    monkeypatch.setattr(
        verify_cpu.importlib.metadata,
        "version",
        lambda name: {"torch": "2.9.0+cpu", "numpy": "2.5.5"}[name],
    )
    with pytest.raises(ValueError, match="dependency changed: torch"):
        verify_cpu.verify(root)
    monkeypatch.setattr(
        verify_cpu.importlib.metadata,
        "version",
        lambda name: {"torch": "2.9.1+cpu", "numpy": "2.5.5"}[name],
    )
    (final / "models/a.joblib").write_bytes(b"modified")
    with pytest.raises(ValueError, match="model changed"):
        verify_cpu.verify(root)

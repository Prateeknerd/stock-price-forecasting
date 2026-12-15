"""Maturity-aware empirical absolute-residual prediction intervals."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT
from src.optimization.report import current
from src.uncertainty.integrity import MANIFEST_SHA256, verify

LEVELS = (0.8, 0.9, 0.95)
WINDOW = 500
MINIMUM = 60
CUTOFF = pd.Timestamp("2025-01-02")


def quantile_radius(residuals, level):
    """Finite-sample order statistic, used descriptively under temporal dependence."""
    values = np.asarray(residuals, dtype=float)
    if not 0 < level < 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid residual sample or coverage level")
    rank = min(len(values), int(np.ceil((len(values) + 1) * level)))
    return float(np.partition(values, rank - 1)[rank - 1])


def radius_at(history, origin, level, *, window=WINDOW, minimum=MINIMUM):
    """Only residuals with maturity strictly before this origin are eligible."""
    eligible = history[(history.trading_date < origin) & (history.maturity < origin)]
    eligible = eligible.sort_values("trading_date").tail(window)
    if len(eligible) < minimum:
        return np.nan, len(eligible)
    errors = (eligible.actual_return - eligible.predicted_return).abs()
    return quantile_radius(errors, level), len(eligible)


def historical_inputs(root: Path = ROOT):
    root = Path(root)
    sources = [
        root / "data/baselines/validation_forecasts.parquet",
        current(root / "data/boosting") / "validation_forecasts.parquet",
        current(root / "data/sequence") / "validation_forecasts.parquet",
        current(root / "data/optimization") / "validation_forecasts.parquet",
    ]
    frames = [pd.read_parquet(path) for path in sources]
    data = pd.concat(frames, ignore_index=True)
    keys = ["ticker", "horizon", "model", "trading_date"]
    if data.duplicated(keys).any() or data.maturity.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Historical forecasts include duplicate or post-validation outcomes")
    if data.trading_date.min() < pd.Timestamp("2022-01-01"):
        raise ValueError("Unexpected validation date")
    if (
        data.maturity.isna().any()
        or (data.maturity <= data.trading_date).any()
        or not np.isfinite(
            data[["actual_return", "predicted_return", "origin_price"]].to_numpy()
        ).all()
        or (data.origin_price <= 0).any()
    ):
        raise ValueError("Invalid historical forecast, price or maturity")
    if not data.groupby(keys[:-1]).size().shape[0] == 48:
        raise ValueError("Expected eight models for two stocks and three horizons")
    shared = data.groupby(["ticker", "horizon", "trading_date"])
    if (
        not shared.model.nunique().eq(8).all()
        or shared.actual_return.nunique().gt(1).any()
        or shared.maturity.nunique().gt(1).any()
        or shared.origin_price.nunique().gt(1).any()
    ):
        raise ValueError("Validation model origins, outcomes or prices differ")
    return data, {str(p.relative_to(root)).replace("\\", "/"): digest(p) for p in sources}


def freeze_calibration(root: Path = ROOT):
    """Create calibration without loading the held-out forecast table."""
    root = Path(root)
    verify(root)
    history, sources = historical_inputs(root)
    rows = []
    for (ticker, horizon, model), group in history.groupby(["ticker", "horizon", "model"]):
        for level in LEVELS:
            radius, count = radius_at(group, CUTOFF, level)
            if not np.isfinite(radius):
                raise ValueError("Insufficient pre-test calibration residuals")
            rows.append(
                {
                    "ticker": ticker,
                    "horizon": horizon,
                    "model": model,
                    "level": level,
                    "radius": radius,
                    "count": count,
                }
            )
    directory = root / "data/uncertainty"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "calibration.parquet"
    if (directory / "freeze.json").exists():
        raise FileExistsError("Uncertainty method is already frozen")
    if path.exists():
        raise FileExistsError("Uncommitted calibration already exists")
    pd.DataFrame(rows).to_parquet(path, index=False)
    specification = {
        "method": "symmetric absolute-residual order statistic",
        "levels": LEVELS,
        "window": WINDOW,
        "minimum": MINIMUM,
        "maturity_rule": "strictly before forecast origin",
        "test_calibration": "fixed at first 2025 origin; no 2025 residual updates",
        "validation_calibration": "recalculate at each origin",
        "cutoff": str(CUTOFF.date()),
        "snapshot": verify(root)["snapshot"],
        "phase9_manifest_sha256": MANIFEST_SHA256,
        "validation_source_hashes": sources,
        "calibration_sha256": digest(path),
        "shap_version": importlib.metadata.version("shap"),
        "explanation_sha256": {
            f"data/explainability/{name}": digest(root / "data/explainability" / name)
            for name in ("observations.parquet", "contributions.parquet", "metadata.json")
        },
        "code_sha256": {
            str(p.relative_to(root)).replace("\\", "/"): digest(p)
            for p in [
                *sorted((root / "src/uncertainty").glob("*.py")),
                *sorted((root / "src/explainability").glob("*.py")),
                root / "pyproject.toml",
                root / "uv.lock",
            ]
        },
    }
    content = json.dumps(specification, sort_keys=True, indent=2).encode()
    atomic_write(directory / "freeze.json", content)
    print("Calibration frozen:", hashlib.sha256(content).hexdigest())
    return directory / "freeze.json"


def verify_calibration(root: Path = ROOT):
    root = Path(root)
    verify(root)
    directory = root / "data/uncertainty"
    spec = json.loads((directory / "freeze.json").read_text())
    if digest(directory / "calibration.parquet") != spec["calibration_sha256"]:
        raise ValueError("Calibration data changed")
    for name, expected in (
        spec["code_sha256"] | spec["validation_source_hashes"] | spec["explanation_sha256"]
    ).items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen calibration input changed: {name}")
    if importlib.metadata.version("shap") != spec["shap_version"]:
        raise ValueError("Frozen SHAP version changed")
    if (
        spec["phase9_manifest_sha256"] != MANIFEST_SHA256
        or spec["window"] != WINDOW
        or spec["minimum"] != MINIMUM
        or tuple(spec["levels"]) != LEVELS
    ):
        raise ValueError("Frozen calibration policy differs from implementation")
    return spec


if __name__ == "__main__":
    freeze_calibration()

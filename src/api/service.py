"""Read-only access to verified frozen research and pipeline artifacts."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch

from marketdata.archive import digest, fingerprint
from marketdata.sample import ROOT
from src.api.schemas import MODELS
from src.baselines.models import feature_list, metrics
from src.features.pipeline import assemble
from src.pipeline.automation import calendar_for
from src.sequence.data import sequences
from src.sequence.model import predict
from src.uncertainty.calibration import verify_calibration
from src.uncertainty.integrity import verify

DERIVED_SHA = "8c4706befd0b25fb34ca10ed05e8403569ba4c120209bc8151bf60a00d692c1b"
TEST_METRICS_SHA = "3d9a2202dc6daafe27c47e906f6905c713980ee8b0e2d6808e48a35bc1250d86"


class Unavailable(Exception):
    """A requested verified artifact or observation is unavailable."""


def plain(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


class ModelManager:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def get(self, manifest, ticker, horizon, family):
        key = f"{family}_{ticker}_{horizon}"
        entry = manifest["models"][key]
        path = self.root / "data/final/models" / entry["file"]
        expected = manifest["artifacts_sha256"][key]
        if digest(path) != expected:
            raise ValueError("Model artifact integrity failure")
        if key in self.cache and self.cache[key][0] == expected:
            return self.cache[key][1], 0.0, True
        started = time.perf_counter()
        model = (
            torch.load(path, map_location="cpu", weights_only=True)
            if family == "lstm"
            else joblib.load(path)
        )
        elapsed = (time.perf_counter() - started) * 1000
        self.cache[key] = (expected, model)
        return model, elapsed, False


class Store:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.models = ModelManager(root)

    def verified(self):
        manifest = verify(self.root)
        spec = verify_calibration(self.root)
        return manifest, spec

    def ready(self):
        self.verified()
        return True

    def snapshot(self, manifest):
        path = self.root / "data/snapshots" / manifest["snapshot"] / "bars.parquet"
        return path, manifest["snapshot"]

    def history(self, ticker, start, end, limit, offset):
        manifest, _ = self.verified()
        path, identity = self.snapshot(manifest)
        with duckdb.connect() as db:
            frame = db.execute(
                "SELECT ticker, trading_date, open, high, low, close, volume, "
                "adj_open, adj_high, adj_low, adj_close, adj_volume FROM read_parquet(?) "
                "WHERE ticker=? AND trading_date BETWEEN ? AND ? "
                "ORDER BY trading_date LIMIT ? OFFSET ?",
                [str(path), ticker, start, end, limit, offset],
            ).df()
        return {
            "source": "alpaca_sip_frozen_snapshot",
            "snapshot": identity,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "data_through": "2025-12-31",
            "availability": "retrospective; publication time unverified",
            "rows": plain(frame),
        }

    def panel(self, path, origin):
        with duckdb.connect() as db:
            bars = db.execute(
                "SELECT ticker,trading_date,adj_close,adj_high,adj_low,adj_volume "
                "FROM read_parquet(?) WHERE trading_date <= ? ORDER BY ticker,trading_date",
                [str(path), origin],
            ).df()
        derived = (
            self.root
            / "data/derived/spy-cash-dividend-back-adjustment-v1"
            / DERIVED_SHA
            / "training.parquet"
        )
        if digest(derived) != DERIVED_SHA:
            raise ValueError("Reconciled training artifact integrity failure")
        corrected = pd.read_parquet(derived)[["ticker", "trading_date", "analysis_close"]]
        frame = bars.merge(
            corrected, on=["ticker", "trading_date"], how="left", validate="one_to_one"
        )
        if frame.loc[frame.trading_date < "2022-01-01", "analysis_close"].isna().any():
            raise ValueError("Missing reconciliation")
        frame["analysis_close"] = frame.analysis_close.fillna(frame.adj_close)
        factor = frame.analysis_close / frame.adj_close
        prices = pd.DataFrame(
            {
                "ticker": frame.ticker,
                "trading_date": frame.trading_date,
                "close": frame.analysis_close,
                "high": frame.adj_high * factor,
                "low": frame.adj_low * factor,
                "volume": frame.adj_volume,
            }
        )
        cal = calendar_for(prices.trading_date.min(), origin)
        sessions = cal.sessions_in_range(prices.trading_date.min(), pd.Timestamp(origin))
        features, _ = assemble(
            prices, sessions, end_exclusive=pd.Timestamp(origin) + pd.Timedelta(days=1)
        )
        panel = features.merge(
            prices[prices.ticker != "SPY"][["ticker", "trading_date", "close"]],
            on=["ticker", "trading_date"],
            validate="one_to_one",
        )
        names = json.loads((self.root / "data/baselines/features.json").read_text())
        if feature_list(panel) != names:
            raise ValueError("Frozen feature order differs")
        return panel, names

    def indicators(self, ticker, start, end, limit, offset):
        manifest, _ = self.verified()
        path, identity = self.snapshot(manifest)
        end = min(pd.Timestamp(end), pd.Timestamp("2025-12-31"))
        panel, _ = self.panel(path, end)
        columns = [
            "trading_date",
            "ticker",
            "price_sma_5",
            "price_sma_20",
            "price_ema_12",
            "price_ema_26",
            "rsi_14",
            "macd_relative",
            "macd_signal_relative",
            "volatility_20",
            "volatility_60",
            "bollinger_width_20",
        ]
        frame = (
            panel[
                (panel.ticker == ticker)
                & (panel.trading_date >= pd.Timestamp(start))
                & (panel.trading_date <= end)
            ]
            .sort_values("trading_date")
            .iloc[offset : offset + limit]
        )
        return {
            "snapshot": identity,
            "source": "alpaca_sip_frozen_snapshot",
            "data_through": "2025-12-31",
            "availability": "retrospective; publication time unverified",
            "basis": "frozen reconciled adjusted-price features; SMA and EMA are relative ratios",
            "rows": plain(frame[columns]),
        }

    def model_list(self):
        manifest, _ = self.verified()
        return {
            "default": "mean",
            "default_rationale": "Best 2025 aggregate; advantage not statistically established",
            "models": [
                {
                    "id": family,
                    "stocks": ["AAPL", "MSFT"],
                    "horizons": [1, 5, 20],
                    "available": True,
                    "versions": {
                        key: sha
                        for key, sha in manifest["artifacts_sha256"].items()
                        if key.startswith(family + "_")
                    },
                }
                for family in MODELS
            ],
        }

    def validation(self, spec):
        frames = []
        for name, sha in spec["validation_source_hashes"].items():
            frame = pd.read_parquet(self.root / name).copy()
            frame["model_version"] = "validation-forecast-sha256:" + sha
            frame["period"] = "validation"
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def compare(self):
        _, spec = self.verified()
        path = self.root / "data/final/test_metrics.parquet"
        if digest(path) != TEST_METRICS_SHA:
            raise ValueError("Frozen test metrics changed")
        test = pd.read_parquet(path).copy()
        test["period"] = "test_2025_frozen"
        val = self.validation(spec)
        rows = []
        for (ticker, horizon, family), group in val.groupby(["ticker", "horizon", "model"]):
            score = metrics(group)
            zero = val[(val.ticker == ticker) & (val.horizon == horizon) & (val.model == "zero")]
            baseline = float(np.abs(zero.actual_return).mean())
            rows.append(
                {
                    "ticker": ticker,
                    "horizon": horizon,
                    "model": family,
                    "period": "validation_2022_2024",
                    **score,
                    "relative_mae_improvement": 1 - score["return_mae"] / baseline,
                }
            )
        columns = [
            "ticker",
            "horizon",
            "model",
            "period",
            "return_mae",
            "return_rmse",
            "price_mae",
            "price_rmse",
            "directional_accuracy",
            "relative_mae_improvement",
            "n",
        ]
        return {
            "note": "Frozen test already evaluated; validation uses verified stored forecasts.",
            "rows": plain(pd.concat([pd.DataFrame(rows), test], ignore_index=True)[columns]),
        }

    def backtest(self, ticker, family, horizon, start, end, limit, offset):
        _, spec = self.verified()
        val = self.validation(spec)
        test = pd.read_parquet(self.root / "data/final/test_forecasts.parquet").copy()
        test["period"] = "test_2025_frozen"
        data = pd.concat([val, test], ignore_index=True)
        data = data[
            (data.ticker == ticker)
            & (data.model == family)
            & (data.horizon == horizon)
            & data.trading_date.between(pd.Timestamp(start), pd.Timestamp(end))
        ].sort_values("trading_date")
        data = data.assign(error=data.predicted_return - data.actual_return)
        cols = [
            "ticker",
            "trading_date",
            "maturity",
            "horizon",
            "model",
            "model_version",
            "period",
            "actual_return",
            "predicted_return",
            "error",
            "origin_price",
            "actual_price",
            "predicted_price",
        ]
        return {
            "rows": plain(data.iloc[offset : offset + limit][cols]),
            "count": len(data),
            "note": "Historical validation and previously frozen 2025 test; not live forecasts.",
        }

    def explanation(self, ticker, family, horizon, origin):
        self.verified()
        if family not in {"optimized_xgboost", "optimized_lightgbm"}:
            raise Unavailable("No explanation for this model")
        obs = pd.read_parquet(self.root / "data/explainability/observations.parquet")
        row = obs[
            (obs.ticker == ticker)
            & (obs.model == family)
            & (obs.horizon == horizon)
            & (obs.trading_date == pd.Timestamp(origin))
        ]
        if len(row) != 1:
            raise Unavailable("No explanation for this origin")
        contrib = pd.read_parquet(self.root / "data/explainability/contributions.parquet")
        values = contrib[
            (contrib.ticker == ticker)
            & (contrib.model == family)
            & (contrib.horizon == horizon)
            & (contrib.trading_date == pd.Timestamp(origin))
        ]
        if (
            len(values) != 34
            or abs(float(values.shap_value.sum() + row.base.iloc[0] - row.prediction.iloc[0]))
            > 1e-6
        ):
            raise ValueError("Explanation additivity failed")
        return {
            "ticker": ticker,
            "model": family,
            "horizon": horizon,
            "origin": str(origin),
            "base": float(row.base.iloc[0]),
            "prediction": float(row.prediction.iloc[0]),
            "contributions": plain(values[["feature", "feature_value", "shap_value"]]),
            "metadata": "Tree-path SHAP; retrospective in-sample final model, not causal.",
        }

    def explanation_origins(self, ticker, family, horizon):
        self.verified()
        if family not in {"optimized_xgboost", "optimized_lightgbm"}:
            raise Unavailable("No explanation for this model")
        obs = pd.read_parquet(self.root / "data/explainability/observations.parquet")
        selected = obs[(obs.ticker == ticker) & (obs.model == family) & (obs.horizon == horizon)]
        return {"origins": sorted(selected.trading_date.dt.strftime("%Y-%m-%d").unique().tolist())}

    def forecast_origins(self, ticker, family, horizon):
        manifest, spec = self.verified()
        val = self.validation(spec)
        test = pd.read_parquet(self.root / "data/final/test_forecasts.parquet")
        items = []
        for label, frame in (("historical_validation", val), ("frozen_2025_historical", test)):
            selection = frame[
                (frame.ticker == ticker) & (frame.model == family) & (frame.horizon == horizon)
            ]
            items.extend(
                {"origin": str(day.date()), "kind": label} for day in selection.trading_date
            )
        seen = {item["origin"] for item in items}
        for meta, frame, _ in self.pipeline_runs(manifest, spec):
            match = frame[
                (frame.ticker == ticker) & (frame.model == family) & (frame.horizon == horizon)
            ]
            if not match.empty and meta["origin"] not in seen:
                kind = (
                    "pipeline_incremental_snapshot"
                    if meta["mode"] == "live" and meta["origin"] > "2025-12-31"
                    else "pipeline_offline_replay"
                )
                items.append({"origin": meta["origin"], "kind": kind})
                seen.add(meta["origin"])
        return {"origins": sorted(items, key=lambda item: item["origin"], reverse=True)}

    def status(self):
        manifest, spec = self.verified()
        path, identity = self.snapshot(manifest)
        with duckdb.connect() as db:
            coverage = db.execute(
                "SELECT ticker, min(trading_date) AS start_date, "
                "max(trading_date) AS end_date, count(*) AS sessions "
                "FROM read_parquet(?) GROUP BY ticker ORDER BY ticker",
                [str(path)],
            ).df()
        runs = self.pipeline_runs(manifest, spec)
        latest = None
        if runs:
            meta, frame, _ = runs[0]
            latest = {
                "run_id": meta["run_id"],
                "origin": meta["origin"],
                "mode": meta["mode"],
                "status": meta["status"],
                "completed_utc": meta["completed_utc"],
                "snapshot": meta["snapshot"],
                "forecast_rows": len(frame),
            }
        return {
            "snapshot": identity,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "coverage": plain(coverage),
            "models_verified": len(manifest["artifacts_sha256"]),
            "validation": "snapshot and frozen artifacts verified",
            "latest_pipeline_run": latest,
            "freshness": "historical snapshot; publication times unverified",
        }

    def pipeline_runs(self, manifest, spec):
        base = self.root / "data/pipeline/runs"
        if not base.exists():
            return []
        runs = []
        for directory in base.iterdir():
            if not directory.is_dir() or len(directory.name) != 64:
                continue
            try:
                meta = json.loads((directory / "manifest.json").read_text())
                forecast_path = directory / "forecasts.parquet"
                if digest(forecast_path) != meta["forecast_sha256"]:
                    continue
                frame = pd.read_parquet(forecast_path)
                ticker_list = sorted(frame.ticker.unique().tolist())
                identity = fingerprint(
                    {
                        "snapshot": meta["snapshot"],
                        "origin": meta["origin"],
                        "tickers": ticker_list,
                        "feature_hash": meta["feature_hash"],
                        "models": meta["models"],
                        "calibration": meta["calibration_sha256"],
                        "pipeline_code_sha256": meta["pipeline_code_sha256"],
                    }
                )
                snap = self.root / "data/pipeline/snapshots" / meta["snapshot"]
                smeta = json.loads((snap / "manifest.json").read_text())
                snap_id = fingerprint(
                    {
                        "bars_sha256": smeta["bars_sha256"],
                        "parent": smeta["parent"],
                        "sources": [s["sha256"] for s in smeta["sources"]],
                    }
                )
                feature_hash = fingerprint(
                    {
                        "features": json.loads(
                            (self.root / "data/baselines/features.json").read_text()
                        ),
                        "config_sha256": digest(self.root / "configs/features.toml"),
                    }
                )
                if (
                    identity != directory.name
                    or meta["run_id"] != identity
                    or snap_id != meta["snapshot"]
                    or digest(snap / "bars.parquet") != smeta["bars_sha256"]
                    or meta["snapshot_sha256"] != smeta["bars_sha256"]
                    or meta["models"] != manifest["artifacts_sha256"]
                    or meta["calibration_sha256"] != spec["calibration_sha256"]
                    or meta["feature_hash"] != feature_hash
                    or meta["pipeline_code_sha256"]
                    != digest(self.root / "src/pipeline/automation.py")
                ):
                    continue
                runs.append((meta, frame, snap / "bars.parquet"))
            except (OSError, KeyError, ValueError, TypeError):
                continue
        return sorted(
            runs, key=lambda item: (item[0]["origin"], item[0]["completed_utc"]), reverse=True
        )

    def forecast(self, ticker, horizon, family, origin):
        manifest, spec = self.verified()
        if origin is not None:
            test = pd.read_parquet(self.root / "data/final/test_forecasts.parquet")
            row = test[
                (test.ticker == ticker)
                & (test.horizon == horizon)
                & (test.model == family)
                & (test.trading_date == pd.Timestamp(origin))
            ]
            if len(row) == 1:
                item = row.iloc[0]
                return self.forecast_result(
                    ticker,
                    horizon,
                    family,
                    str(origin),
                    float(item.predicted_return),
                    float(item.origin_price),
                    manifest,
                    spec,
                    "frozen_2025_historical",
                    manifest["snapshot"],
                    None,
                    None,
                    None,
                )
            historical = self.validation(spec)
            row = historical[
                (historical.ticker == ticker)
                & (historical.horizon == horizon)
                & (historical.model == family)
                & (historical.trading_date == pd.Timestamp(origin))
            ]
            if len(row) == 1:
                item = row.iloc[0]
                value, price = float(item.predicted_return), float(item.origin_price)
                return {
                    "ticker": ticker,
                    "horizon": horizon,
                    "origin": str(origin),
                    "model": family,
                    "model_version": item.model_version,
                    "predicted_return": value,
                    "origin_price": price,
                    "predicted_price": price * np.exp(value),
                    "intervals": [],
                    "calibration_sha256": None,
                    "interval_note": "No verified historical interval is served for this origin.",
                    "forecast_kind": "historical_validation",
                    "snapshot": manifest["snapshot"],
                    "data_through": str(origin),
                    "freshness": "Retrospective snapshot; publication time unverified.",
                    "generated_utc": None,
                    "historical_generation_time": "not recorded",
                    "model_load_ms": None,
                    "timing": None,
                }
        for meta, saved, snapshot in self.pipeline_runs(manifest, spec):
            if origin is not None and str(origin) != meta["origin"]:
                continue
            match = saved[
                (saved.ticker == ticker) & (saved.horizon == horizon) & (saved.model == family)
            ]
            if len(match) != 3:
                continue
            panel, names = self.panel(snapshot, meta["origin"])
            seq = sequences(panel, ticker, names, 30)
            if seq.rows.empty or seq.rows.trading_date.iloc[-1] != pd.Timestamp(meta["origin"]):
                raise ValueError("Forecast origin lacks complete features")
            model, load_ms, cached = self.models.get(manifest, ticker, horizon, family)
            start = time.perf_counter()
            if family == "lstm":
                value = float(
                    predict(model, seq.windows[-1:], names, device=torch.device("cpu"))[0]
                )
            elif family in {"zero", "mean"}:
                value = float(model["constant"])
            else:
                value = float(model.predict(seq.rows.iloc[[-1]][names])[0])
            inference_ms = (time.perf_counter() - start) * 1000
            if not np.isfinite(value) or not np.allclose(
                match.predicted_return, value, atol=1e-6, rtol=1e-4
            ):
                raise ValueError("Inference differs from verified pipeline artifact")
            price = float(seq.rows.close.iloc[-1])
            if not np.allclose(match.origin_price, price, atol=1e-8, rtol=1e-9):
                raise ValueError("Origin price differs from verified pipeline artifact")
            if meta["mode"] == "live" and meta["origin"] > "2025-12-31":
                label = "pipeline_incremental_snapshot"
            else:
                label = "pipeline_offline_replay"
            return self.forecast_result(
                ticker,
                horizon,
                family,
                meta["origin"],
                value,
                price,
                manifest,
                spec,
                label,
                meta["snapshot"],
                datetime.now(UTC).isoformat(),
                load_ms,
                {
                    "inference_ms": inference_ms,
                    "model_cached": cached,
                    "pipeline_completed_utc": meta["completed_utc"],
                },
            )
        raise Unavailable("Forecast origin or pipeline artifact unavailable")

    def forecast_result(
        self,
        ticker,
        horizon,
        family,
        origin,
        value,
        price,
        manifest,
        spec,
        kind,
        snapshot,
        generated,
        load_ms,
        timing,
    ):
        calibration = pd.read_parquet(self.root / "data/uncertainty/calibration.parquet")
        cell = calibration[
            (calibration.ticker == ticker)
            & (calibration.horizon == horizon)
            & (calibration.model == family)
        ]
        if len(cell) != 3 or set(cell.level) != {0.8, 0.9, 0.95}:
            raise ValueError("Frozen interval calibration unavailable")
        intervals = []
        for item in cell.sort_values("level").itertuples():
            lower, upper = value - item.radius, value + item.radius
            intervals.append(
                {
                    "nominal_coverage": item.level,
                    "lower_return": lower,
                    "upper_return": upper,
                    "lower_price": price * np.exp(lower),
                    "upper_price": price * np.exp(upper),
                }
            )
        key = f"{family}_{ticker}_{horizon}"
        return {
            "ticker": ticker,
            "origin": origin,
            "model": family,
            "model_version": manifest["artifacts_sha256"][key],
            "horizon": horizon,
            "predicted_return": value,
            "origin_price": price,
            "predicted_price": price * np.exp(value),
            "intervals": intervals,
            "calibration_sha256": spec["calibration_sha256"],
            "interval_note": "Coverage is not guaranteed; optimized LightGBM 90% intervals "
            "had about 85% supplementary 2025 coverage.",
            "forecast_kind": kind,
            "snapshot": snapshot,
            "data_through": origin,
            "freshness": "Snapshot publication time and real-time availability unverified.",
            "generated_utc": generated,
            "historical_generation_time": "not recorded" if generated is None else None,
            "model_load_ms": load_ms,
            "timing": timing,
        }

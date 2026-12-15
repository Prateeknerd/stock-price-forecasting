"""Local, immutable daily forecasting pipeline using frozen research artifacts."""

import argparse
import json
import logging
import shutil
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import duckdb
import exchange_calendars as xcals
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from marketdata.alpaca import DataError
from marketdata.archive import atomic_write, digest, fingerprint
from marketdata.ingest import get_inputs
from marketdata.sample import ROOT
from marketdata.validation import SCHEMA, validated_rows
from research.training import build_training
from src.baselines.models import feature_list
from src.features.pipeline import assemble
from src.sequence.data import sequences
from src.sequence.model import predict
from src.uncertainty.calibration import verify_calibration
from src.uncertainty.integrity import verify

UNIVERSE = ("AAPL", "MSFT", "SPY")
HORIZONS = (1, 5, 20)
FAMILIES = (
    "zero",
    "mean",
    "ridge",
    "xgboost",
    "lightgbm",
    "lstm",
    "optimized_xgboost",
    "optimized_lightgbm",
)
LOG = logging.getLogger(__name__)


def event(name, **fields):
    LOG.info(json.dumps({"event": name, **fields}, sort_keys=True))


def calendar_for(start, end):
    return xcals.get_calendar(
        "XNYS",
        start=pd.Timestamp(start) - pd.Timedelta(days=14),
        end=pd.Timestamp(end) + pd.Timedelta(days=90),
    )


def validate_schedule(origin, now=None):
    """Reject non-sessions and runs before close plus a conservative 30 minutes."""
    origin = pd.Timestamp(origin).normalize()
    cal = calendar_for(origin, origin)
    if not cal.is_session(origin):
        raise ValueError("Forecast origin is not an XNYS session")
    now = pd.Timestamp(now or datetime.now(UTC))
    if now.tzinfo is None:
        raise ValueError("Current time must include a timezone")
    if now < cal.session_close(origin) + pd.Timedelta(minutes=30):
        raise ValueError("Session has not closed with the configured delay")
    return cal


def verify_actions(old_row, rows, actions):
    """Require unchanged overlap and reject events or unexplained adjustment steps."""
    if not rows or rows[0]["trading_date"] != old_row["trading_date"]:
        raise DataError("Missing overlap session for adjustment validation")
    for name in (
        "open",
        "high",
        "low",
        "close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "volume",
        "adj_volume",
    ):
        if not np.isclose(rows[0][name], old_row[name], rtol=1e-9, atol=1e-8):
            raise DataError("Historical overlap revised; corporate-action review required")
    if actions:
        raise DataError(
            "Corporate action detected; manual reconciliation required before forecasts"
        )
    for previous, current in zip(rows, rows[1:], strict=False):
        before = previous["adj_close"] / previous["close"]
        after = current["adj_close"] / current["close"]
        if (
            abs(after / before - 1) > 0.0005
            or abs(current["close"] / previous["close"] - 1) >= 0.20
        ):
            raise DataError("Unexplained price or adjustment change; review required")


def update_bars(previous, end, raw_root, *, inputs=get_inputs, refresh=False):
    """Fetch one overlap plus missing sessions, validating all three instruments."""
    previous = previous.copy()
    previous["trading_date"] = pd.to_datetime(previous.trading_date).dt.date
    if previous.duplicated(["ticker", "trading_date"]).any() or set(previous.ticker) != set(
        UNIVERSE
    ):
        raise DataError("Invalid source universe or duplicate sessions")
    last = previous.trading_date.max()
    if any(previous[previous.ticker == t].trading_date.max() != last for t in UNIVERSE):
        raise DataError("Source tickers have different final sessions")
    if end < last:
        raise ValueError("End precedes the snapshot")
    if end == last:
        return previous, []
    cal = calendar_for(last, end)
    rows, sources = [], []
    for ticker in UNIVERSE:
        payload, metadata = inputs(raw_root, ticker, last, end, refresh)
        block = validated_rows(ticker, payload["raw"], payload["all"], cal, last, end)
        old = (
            previous[(previous.ticker == ticker) & (previous.trading_date == last)]
            .iloc[0]
            .to_dict()
        )
        verify_actions(old, block, payload["actions"])
        rows.extend(block[1:])
        if len(metadata) != 3:
            raise DataError("Missing provider provenance")
        sources.extend(
            dict(item, records=len(payload[kind]))
            for item, kind in zip(metadata, ("raw", "all", "actions"), strict=True)
        )
    combined = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    if combined.duplicated(["ticker", "trading_date"]).any():
        raise DataError("Duplicate rows after update")
    return combined.sort_values(["ticker", "trading_date"]).reset_index(drop=True), sources


def snapshot(root, bars, sources, parent):
    """Store immutable content-addressed Parquet and metadata without replacing history."""
    directory = root / "data/pipeline/snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=directory))
    try:
        table = pa.Table.from_pandas(bars, schema=SCHEMA, preserve_index=False)
        pq.write_table(table, stage / "bars.parquet", compression="zstd")
        sha = digest(stage / "bars.parquet")
        identity = fingerprint(
            {"bars_sha256": sha, "parent": parent, "sources": [s["sha256"] for s in sources]}
        )
        target = directory / identity
        metadata = {
            "snapshot": identity,
            "parent": parent,
            "bars_sha256": sha,
            "created_utc": datetime.now(UTC).isoformat(),
            "provider": "alpaca",
            "sources": sources,
            "rows": len(bars),
        }
        (stage / "manifest.json").write_text(json.dumps(metadata, sort_keys=True, indent=2))
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
        saved = json.loads((target / "manifest.json").read_text())
        if (
            saved["snapshot"] != identity
            or saved["bars_sha256"] != sha
            or digest(target / "bars.parquet") != sha
        ):
            raise DataError("Snapshot verification failed")
        return target, saved
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def features_for(root, bars, origin):
    """Recreate the Phase 9 reconciled features, clipping all inputs at origin."""
    bars = bars.copy()
    bars["trading_date"] = pd.to_datetime(bars.trading_date)
    bars = bars[bars.trading_date <= pd.Timestamp(origin)].copy()
    if set(bars.ticker) != set(UNIVERSE) or bars.trading_date.max() != pd.Timestamp(origin):
        raise ValueError("Missing instruments or forecast origin")
    corrected, _, _ = build_training(root)
    frame = bars.merge(
        corrected[["ticker", "trading_date", "analysis_close"]],
        on=["ticker", "trading_date"],
        how="left",
        validate="one_to_one",
    )
    if frame.loc[frame.trading_date < "2022-01-01", "analysis_close"].isna().any():
        raise ValueError("Missing historical SPY reconciliation")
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
    x, _ = assemble(prices, sessions, end_exclusive=pd.Timestamp(origin) + pd.Timedelta(days=1))
    panel = x.merge(
        prices[prices.ticker != "SPY"][["ticker", "trading_date", "close"]],
        on=["ticker", "trading_date"],
        validate="one_to_one",
    )
    names = json.loads((root / "data/baselines/features.json").read_text())
    if len(names) != 34 or feature_list(panel) != names:
        raise ValueError("Frozen predictor list is invalid")
    for ticker in ("AAPL", "MSFT"):
        seq = sequences(panel, ticker, names, 30)
        if seq.rows.empty or seq.rows.trading_date.iloc[-1] != pd.Timestamp(origin):
            raise ValueError("Forecast origin lacks complete feature warm-up")
    return panel, names, cal


def forecasts(root, panel, names, cal, origin, tickers, manifest):
    if (
        not tickers
        or not set(tickers).issubset({"AAPL", "MSFT"})
        or len(set(tickers)) != len(tickers)
    ):
        raise ValueError("Unsupported or duplicate forecast tickers")
    calibration = pd.read_parquet(root / "data/uncertainty/calibration.parquet")
    sessions = cal.sessions_in_range(
        pd.Timestamp(origin), pd.Timestamp(origin) + pd.Timedelta(days=60)
    )
    output = []
    generated = datetime.now(UTC).isoformat()
    for ticker in tickers:
        seq = sequences(panel, ticker, names, 30)
        row = seq.rows.iloc[[-1]]
        if row.trading_date.iloc[0] != pd.Timestamp(origin):
            raise ValueError("Forecast origin is not the final feature session")
        price = float(row.close.iloc[0])
        for horizon in HORIZONS:
            maturity = sessions[horizon]
            for family in FAMILIES:
                key = f"{family}_{ticker}_{horizon}"
                path = root / "data/final/models" / manifest["models"][key]["file"]
                model_hash = manifest["artifacts_sha256"][key]
                if digest(path) != model_hash:
                    raise ValueError("Model integrity failure")
                if family == "lstm":
                    model = torch.load(path, map_location="cpu", weights_only=True)
                    value = float(
                        predict(model, seq.windows[-1:], names, device=torch.device("cpu"))[0]
                    )
                else:
                    model = joblib.load(path)
                    value = float(
                        model["constant"]
                        if family in ("zero", "mean")
                        else model.predict(row[names])[0]
                    )
                if not np.isfinite(value) or not np.isfinite(price) or price <= 0:
                    raise ValueError("Invalid forecast or origin price")
                cell = calibration[
                    (calibration.ticker == ticker)
                    & (calibration.horizon == horizon)
                    & (calibration.model == family)
                ]
                if set(cell.level) != {0.8, 0.9, 0.95} or len(cell) != 3:
                    raise ValueError("Missing calibrated intervals")
                for item in cell.itertuples():
                    lower, upper = value - item.radius, value + item.radius
                    output.append(
                        {
                            "ticker": ticker,
                            "origin": pd.Timestamp(origin),
                            "generated_utc": generated,
                            "maturity": maturity,
                            "horizon": horizon,
                            "model": family,
                            "model_sha256": model_hash,
                            "origin_price": price,
                            "predicted_return": value,
                            "predicted_price": price * np.exp(value),
                            "level": item.level,
                            "lower_return": lower,
                            "upper_return": upper,
                            "lower_price": price * np.exp(lower),
                            "upper_price": price * np.exp(upper),
                        }
                    )
    result = pd.DataFrame(output)
    if (
        not np.isfinite(result.select_dtypes(include="number").to_numpy()).all()
        or (result.lower_price > result.upper_price).any()
    ):
        raise ValueError("Invalid forecast intervals")
    return result


def run(
    root=ROOT,
    *,
    origin,
    live=False,
    tickers=("AAPL", "MSFT"),
    start=None,
    refresh=False,
    inputs=get_inputs,
):
    root = Path(root)
    started = datetime.now(UTC).isoformat()
    origin = date.fromisoformat(str(origin))
    validate_schedule(origin)
    manifest = verify(root)
    spec = verify_calibration(root)
    source = root / "data/snapshots" / manifest["snapshot"] / "bars.parquet"
    # Incremental snapshots never replace the research snapshot.
    pointer = root / "data/pipeline/latest.txt"
    parent = manifest["snapshot"]
    if live and pointer.exists():
        parent = pointer.read_text().strip()
        folder = root / "data/pipeline/snapshots" / parent
        meta = json.loads((folder / "manifest.json").read_text())
        if meta["snapshot"] != parent or digest(folder / "bars.parquet") != meta["bars_sha256"]:
            raise DataError("Incremental source snapshot changed")
        source = folder / "bars.parquet"
    with duckdb.connect() as db:
        bars = db.execute(
            "SELECT * FROM read_parquet(?) ORDER BY ticker, trading_date", [str(source)]
        ).df()
    initial_rows = len(bars)
    if start is not None:
        if not live:
            raise ValueError("An explicit start is only valid for live incremental updates")
        last = pd.to_datetime(bars.trading_date).max()
        expected = calendar_for(last, origin).next_session(last).date()
        if date.fromisoformat(str(start)) != expected:
            raise ValueError("Start must be the next session after the current snapshot")
    if live:
        bars, sources = update_bars(
            bars, origin, root / "data/pipeline/raw", inputs=inputs, refresh=refresh
        )
    else:
        sources = []
        bars = bars[pd.to_datetime(bars.trading_date) <= pd.Timestamp(origin)].copy()
    if live and pointer.exists() and not sources:
        pass
    else:
        _, meta = snapshot(root, bars, sources, parent)
    retrieved_records = sum(item["records"] for item in sources)
    event(
        "snapshot_verified",
        snapshot=meta["snapshot"],
        rows=meta["rows"],
        retrieved_records=retrieved_records,
    )
    panel, names, cal = features_for(root, bars, origin)
    feature_hash = fingerprint(
        {"features": names, "config_sha256": digest(root / "configs/features.toml")}
    )
    identity = fingerprint(
        {
            "snapshot": meta["snapshot"],
            "origin": str(origin),
            "tickers": sorted(tickers),
            "feature_hash": feature_hash,
            "models": manifest["artifacts_sha256"],
            "calibration": spec["calibration_sha256"],
            "pipeline_code_sha256": digest(Path(__file__)),
        }
    )
    dest = root / "data/pipeline/runs" / identity
    if dest.exists():
        saved = json.loads((dest / "manifest.json").read_text())
        if (
            saved["run_id"] != identity
            or digest(dest / "forecasts.parquet") != saved["forecast_sha256"]
        ):
            raise DataError("Existing run failed integrity verification")
        if live:
            atomic_write(pointer, meta["snapshot"].encode())
        event("run_reused", run_id=identity)
        return dest
    result = forecasts(root, panel, names, cal, origin, tickers, manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        result.to_parquet(stage / "forecasts.parquet", index=False)
        report = {
            "run_id": identity,
            "status": "completed",
            "started_utc": started,
            "completed_utc": datetime.now(UTC).isoformat(),
            "mode": "live" if live else "offline_replay",
            "provider": "alpaca",
            "origin": str(origin),
            "snapshot": meta["snapshot"],
            "snapshot_sha256": meta["bars_sha256"],
            "retrieved_records": retrieved_records,
            "new_session_records": max(0, len(bars) - initial_rows),
            "validation": "passed",
            "features": "passed",
            "forecast_generation": "passed",
            "forecast_rows": len(result),
            "feature_hash": feature_hash,
            "pipeline_code_sha256": digest(Path(__file__)),
            "models": manifest["artifacts_sha256"],
            "calibration_sha256": spec["calibration_sha256"],
            "forecast_sha256": digest(stage / "forecasts.parquet"),
            "warnings": [
                "Retrospective adjusted prices lack historical availability timestamps",
                "Corporate-action completeness cannot be independently established",
                "Frozen intervals have no guaranteed coverage and may be stale",
            ],
        }
        (stage / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2))
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    if live:
        atomic_write(pointer, meta["snapshot"].encode())
    event("run_completed", run_id=identity, forecast_rows=len(result))
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dates = parser.add_mutually_exclusive_group(required=True)
    dates.add_argument("--origin", help="XNYS session YYYY-MM-DD")
    dates.add_argument("--today", action="store_true", help="Skip non-session US Eastern dates")
    parser.add_argument("--live", action="store_true", help="Retrieve an incremental Alpaca update")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch cached update requests")
    parser.add_argument("--start", help="Optional first new session YYYY-MM-DD")
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = datetime.now(UTC).isoformat()
    try:
        origin = args.origin
        if args.today:
            origin = str(datetime.now(ZoneInfo("America/New_York")).date())
            if not calendar_for(origin, origin).is_session(pd.Timestamp(origin)):
                event("non_session_skipped", origin=origin)
                return 0
            try:
                validate_schedule(origin)
            except ValueError:
                event("not_ready_skipped", origin=origin)
                return 0
        path = run(
            origin=origin,
            live=args.live,
            tickers=tuple(args.tickers),
            start=args.start,
            refresh=args.refresh,
        )
    except Exception as exc:
        reason = (
            str(exc)
            if isinstance(exc, (ValueError, DataError))
            else "Artifact or input unavailable"
        )
        failure = {
            "event": "run_failed",
            "execution_id": uuid4().hex,
            "started_utc": started,
            "completed_utc": datetime.now(UTC).isoformat(),
            "origin": args.origin if not args.today else "US Eastern today",
            "error_type": type(exc).__name__,
            "reason": reason,
        }
        atomic_write(
            ROOT / "data/pipeline/failures" / f"{failure['execution_id']}.json",
            json.dumps(failure).encode(),
        )
        event("run_failed", **{k: v for k, v in failure.items() if k != "event"})
        return 1
    print(json.dumps({"event": "pipeline_result", "run_id": path.name}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

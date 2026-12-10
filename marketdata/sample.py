"""Run the small, fixed Alpaca entitlement and adjustment probes."""

import argparse
import json
import logging
import math
import shutil
import sys
import tempfile
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

import exchange_calendars as xcals
import pyarrow as pa
import pyarrow.parquet as pq

from .alpaca import DataError, credentials, fetch_bars
from .archive import digest, fingerprint, load_reference
from .queries import missing_sessions, summary
from .validation import SCHEMA, validated_rows

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = (
    (date(2016, 1, 4), date(2016, 1, 6)),
    (date(2020, 8, 27), date(2020, 9, 1)),
    (date(2024, 11, 19), date(2024, 11, 29)),
    (date(2025, 12, 29), date(2025, 12, 31)),
)


def check_actions(rows):
    index = {(r["ticker"], r["trading_date"]): r for r in rows}

    def factor(ticker, day):
        row = index[ticker, date.fromisoformat(day)]
        return row["adj_close"] / row["close"]

    split = factor("AAPL", "2020-08-31") / factor("AAPL", "2020-08-28")
    if not math.isclose(split, 4, rel_tol=0.001):
        raise DataError("AAPL split factor disagrees with issuer record.")
    before = index["MSFT", date(2024, 11, 20)]["close"]
    step = factor("MSFT", "2024-11-20") / factor("MSFT", "2024-11-21")
    implied_cash = before * (1 - step)
    if not math.isclose(implied_cash, 0.83, abs_tol=0.05):
        raise DataError("MSFT dividend factor disagrees with issuer record.")
    return {"aapl_forward_split": split, "msft_implied_cash_dividend_usd": implied_cash}


def verify_bundle(path, plan):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["sha256"]
    if manifest["plan"] != plan or set(hashes) != {"bars.parquet", "responses.json"}:
        raise DataError("Sample manifest does not match the request.")
    if path.name != fingerprint(hashes) or any(digest(path / k) != v for k, v in hashes.items()):
        raise DataError("Sample snapshot integrity check failed.")
    return manifest


def run_sample(directory, *, refresh=False, fetch=fetch_bars, auth=credentials):
    with (ROOT / "configs/research.toml").open("rb") as stream:
        config = tomllib.load(stream)
    market = config["market"]
    tickers = ["AAPL", "MSFT", "SPY"]
    if (
        market["provider"],
        market["calendar"],
        market["feed"],
        market["frequency"],
        market["currency"],
        market["timezone"],
        config["forecast"]["adjustment"],
    ) != ("alpaca", "XNYS", "sip", "1Day", "USD", "America/New_York", "all"):
        raise DataError("The fixed sample audit requires the US SIP daily research protocol.")
    plan = {
        "version": 1,
        "tickers": tickers,
        "provider": "alpaca",
        "feed": "sip",
        "timeframe": "1Day",
        "asof": "-",
        "calendar": market["calendar"],
        "adjustments": ["raw", "all"],
        "windows": [[a.isoformat(), b.isoformat()] for a, b in WINDOWS],
    }
    directory.mkdir(exist_ok=True, parents=True)
    pointer = directory / (fingerprint(plan) + ".txt")
    if pointer.exists() and not refresh:
        identity = load_reference(pointer)
        path = directory / identity
        verify_bundle(path, plan)
        return path
    headers = auth()
    calendar = xcals.get_calendar(market["calendar"], start="2015", end="2026")
    rows, responses = [], []
    for start, end in WINDOWS:
        for ticker in tickers:
            raw = fetch(ticker, start, end, "raw", headers)
            adjusted = fetch(ticker, start, end, "all", headers)
            rows.extend(validated_rows(ticker, raw, adjusted, calendar, start, end))
            responses.append(
                {
                    "ticker": ticker,
                    "start": str(start),
                    "end": str(end),
                    "raw": raw,
                    "all": adjusted,
                }
            )
    events = check_actions(rows)
    rows.sort(key=lambda r: (r["ticker"], r["trading_date"]))
    stage = Path(tempfile.mkdtemp(dir=directory))
    try:
        (stage / "responses.json").write_text(
            json.dumps(responses, sort_keys=True), encoding="utf-8"
        )
        bars = stage / "bars.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), bars, compression="zstd")
        days = [day for a, b in WINDOWS for day in calendar.sessions_in_range(a, b).date]
        if missing_sessions(bars, tickers, days):
            raise DataError("Missing expected sessions in the stored sample.")
        hashes = {name: digest(stage / name) for name in ("responses.json", "bars.parquet")}
        manifest = {
            "plan": plan,
            "retrieved_utc": datetime.now(UTC).isoformat(),
            "sha256": hashes,
            "parquet_bytes": bars.stat().st_size,
            "action_checks": events,
            "summary": summary(bars),
            "missing_sessions": 0,
            "calendar_version": xcals.__version__,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
        dest = directory / fingerprint(hashes)
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
        verify_bundle(dest, plan)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as link:
            link.write(dest.name)
        Path(link.name).replace(pointer)
        return dest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Request a fresh provider snapshot")
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    try:
        path = run_sample(ROOT / "data/samples", refresh=args.refresh)
    except (DataError, OSError, ValueError, KeyError) as exc:
        message = str(exc) if isinstance(exc, DataError) else type(exc).__name__
        print(json.dumps({"event": "sample_failed", "reason": message}), file=sys.stderr)
        return 1
    print(json.dumps({"event": "sample_verified", "snapshot": path.name}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

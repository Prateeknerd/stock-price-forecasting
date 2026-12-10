"""Ingest and audit the configured daily history, reusing verified responses."""

import argparse
import json
import logging
import re
import shutil
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import exchange_calendars as xcals
import pyarrow as pa
import pyarrow.parquet as pq

from .alpaca import DataError, credentials, fetch_actions, fetch_bars
from .archive import archive_response, atomic_write, digest, fingerprint
from .queries import missing_sessions, summary
from .sample import ROOT, run_sample
from .validation import SCHEMA, validated_rows


def get_inputs(raw_root, ticker, start, end, refresh=False):
    base = {"provider": "alpaca", "ticker": ticker, "start": str(start), "end": str(end)}
    records, sources = {}, []
    for basis in ("raw", "all"):
        request = base | {
            "endpoint": "v2/stocks/{symbol}/bars",
            "timeframe": "1Day",
            "feed": "sip",
            "adjustment": basis,
            "asof": "-",
            "sort": "asc",
        }
        records[basis], meta = archive_response(
            raw_root,
            request,
            lambda b=basis: fetch_bars(ticker, start, end, b, credentials()),
            refresh,
        )
        sources.append(meta)
    # The API filters by process date. Ex-dates near a boundary can fall in a different year.
    action_start = start - timedelta(days=90)
    action_end = min(end + timedelta(days=90), datetime.now(UTC).date())
    request = base | {
        "endpoint": "v1/corporate-actions",
        "region": "us",
        "data_quality": "complete",
        "start": str(action_start),
        "end": str(action_end),
    }
    action_records, meta = archive_response(
        raw_root,
        request,
        lambda: fetch_actions(ticker, action_start, action_end, credentials()),
        refresh,
    )
    records["actions"] = [
        row
        for row in action_records
        if str(start)
        <= (row.get("ex_date") or row.get("effective_date") or row["process_date"])
        <= str(end)
    ]
    sources.append(meta)
    return records, sources


def inspect_changes(rows, actions, test_start):
    observations = []
    by_date = defaultdict(list)
    for action in actions:
        by_date[action.get("ex_date") or action.get("effective_date")].append(action["action_type"])
    # Quantization of quotes can move this ratio slightly on ordinary days.
    for before, after in zip(rows, rows[1:], strict=False):
        day = str(after["trading_date"])
        f_before = before["adj_close"] / before["close"]
        f_after = after["adj_close"] / after["close"]
        shifted = abs(f_after / f_before - 1) > 0.0005
        # Only structural corporate-action checks cross the holdout boundary.
        jump = (
            after["trading_date"] < test_start and abs(after["close"] / before["close"] - 1) >= 0.20
        )
        if shifted or jump:
            observations.append(
                {
                    "date": day,
                    "factor_step_over_5bp": shifted,
                    "raw_jump_at_least_20pct": True if jump else None,
                    "provider_actions_on_ex_date": by_date.get(day, []),
                }
            )
    return observations


def ingest(config, root, *, refresh=False, inputs=get_inputs, sample=run_sample):
    market = config["market"]
    start, end = market["start"], market["end"]
    tickers = [*market["stocks"], market["benchmark"]]
    if (
        not isinstance(start, date)
        or not isinstance(end, date)
        or start > end
        or not tickers
        or len(tickers) != len(set(tickers))
        or any(not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", t) for t in tickers)
    ):
        raise DataError("Invalid period or ticker universe.")
    if (
        market["provider"],
        market["feed"],
        market["frequency"],
        market["currency"],
        market["timezone"],
        market["calendar"],
        config["forecast"]["adjustment"],
    ) != ("alpaca", "sip", "1Day", "USD", "America/New_York", "XNYS", "all"):
        raise DataError("This pipeline supports the configured US SIP daily market only.")
    evidence = sample(root / "samples")
    calendar = xcals.get_calendar(
        market["calendar"], start=start - timedelta(days=14), end=end + timedelta(days=14)
    )
    days = list(calendar.sessions_in_range(start, end).date)
    if not days:
        raise DataError("The requested range contains no trading sessions.")
    test_start = config["evaluation"]["test_start"]
    references = config.get("audit", {}).get("reference_dividend_dates", {})
    plan = {
        "version": 1,
        "market": market,
        "calendar_version": xcals.__version__,
        "holdout_start": str(test_start),
        "sample_snapshot": evidence.name,
        "reference_dividend_dates": references,
    }
    plan = json.loads(json.dumps(plan, default=str))
    sources, rows, diagnostics = [], [], {}
    for ticker in sorted(tickers):
        payload, metadata = inputs(root / "raw", ticker, start, end, refresh)
        sources.extend(metadata)
        block = validated_rows(ticker, payload["raw"], payload["all"], calendar, start, end)
        actions = payload["actions"]
        flags = inspect_changes(block, actions, test_start)
        dividend_dates = {a.get("ex_date") for a in actions if a["action_type"] == "cash_dividends"}
        steps = {f["date"] for f in flags if f["factor_step_over_5bp"]}
        diagnostics[ticker] = {
            "raw_rows": len(payload["raw"]),
            "adjusted_rows": len(payload["all"]),
            "action_counts": dict(Counter(a["action_type"] for a in actions)),
            "adjustment_and_jump_flags": flags,
            "reference_dividend_checks": [
                {
                    "ex_date": str(day),
                    "provider_action_present": str(day) in dividend_dates,
                    "factor_step_over_5bp": str(day) in steps if day > days[0] else None,
                }
                for day in references.get(ticker, [])
                if start <= day <= end
            ],
        }
        rows.extend(block)
        logging.info(
            json.dumps({"event": "ticker_validated", "ticker": ticker, "records": len(block)})
        )

    dest_root = root / "snapshots"
    dest_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest_root))
    try:
        parquet = stage / "bars.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), parquet, compression="zstd")
        counts = summary(parquet)
        missing = missing_sessions(parquet, tickers, days)
        if missing or sum(c["records"] for c in counts) != len(tickers) * len(days):
            raise DataError("Stored Parquet rows do not reconcile to expected sessions.")
        audit = {
            "expected_sessions_per_ticker": len(days),
            "summary": counts,
            "missing_sessions": missing,
            "validation_failures": 0,
            "tickers": diagnostics,
            "price_basis": "Separate raw and all-adjusted OHLCV. USD US equity universe.",
            "limitations": [
                "Retrospective bars and action revisions lack historical availability timestamps.",
                "A missing corporate-action record is not evidence of no action.",
            ],
        }
        (stage / "audit.json").write_text(
            json.dumps(audit, default=str, indent=2), encoding="utf-8"
        )
        files = {
            name: {"sha256": digest(stage / name), "bytes": (stage / name).stat().st_size}
            for name in ("bars.parquet", "audit.json")
        }
        identity = fingerprint(
            {"plan": plan, "files": files, "sources": [x["sha256"] for x in sources]}
        )
        dest = dest_root / identity
        manifest = {
            "snapshot": identity,
            "created_utc": datetime.now(UTC).isoformat(),
            "plan": plan,
            "inputs": sources,
            "files": files,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
        saved = json.loads((dest / "manifest.json").read_text())
        if (
            saved["files"] != files
            or saved["plan"] != plan
            or saved["snapshot"] != identity
            or [x["sha256"] for x in saved["inputs"]] != [x["sha256"] for x in sources]
            or any(digest(dest / name) != meta["sha256"] for name, meta in files.items())
        ):
            raise DataError("Historical snapshot failed verification.")
        atomic_write(dest_root / "latest.txt", identity.encode())
        return dest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.toml")
    parser.add_argument(
        "--refresh", action="store_true", help="Recheck provider payloads for revisions"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        with args.config.open("rb") as stream:
            config = tomllib.load(stream)
        result = ingest(config, ROOT / "data", refresh=args.refresh)
    except (KeyError, OSError, ValueError, DataError) as exc:
        reason = str(exc) if isinstance(exc, DataError) else type(exc).__name__
        print(json.dumps({"event": "ingestion_failed", "reason": reason}), file=sys.stderr)
        return 1
    print(json.dumps({"event": "historical_snapshot_verified", "snapshot": result.name}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

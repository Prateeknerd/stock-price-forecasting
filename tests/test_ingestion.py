"""Full workflow tests run offline with synthetic bars and action payloads."""

import json
import tomllib
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from marketdata.alpaca import NY, DataError, fetch_actions
from marketdata.archive import archive_response
from marketdata.ingest import get_inputs, ingest, inspect_changes
from marketdata.sample import ROOT


def test_action_pagination_and_merger_roles():
    pages = iter(
        [
            {
                "corporate_actions": {
                    "cash_mergers": [
                        {"acquirer_symbol": "MSFT", "acquiree_symbol": "TEST", "id": "example"}
                    ]
                },
                "next_page_token": "two",
            },
            {"corporate_actions": {}, "next_page_token": None},
        ]
    )
    records = fetch_actions(
        "MSFT", date(2020, 1, 1), date(2020, 1, 31), {}, get=lambda *a: next(pages)
    )
    assert records[0]["action_type"] == "cash_mergers"
    with pytest.raises(DataError, match="symbol mismatch"):
        fetch_actions(
            "SPY",
            date(2020, 1, 1),
            date(2020, 1, 31),
            {},
            get=lambda *a: {"corporate_actions": {"cash_dividends": [{"symbol": "TEST"}]}},
        )


def test_archive_keeps_revisions_and_detects_corruption(tmp_path):
    request = {"ticker": "TEST", "basis": "raw"}
    first = archive_response(tmp_path, request, lambda: [1])[1]
    _, cached = archive_response(tmp_path, request, lambda: pytest.fail("network used"))
    assert first == cached
    second = archive_response(tmp_path, request, lambda: [2], True)[1]
    assert first["sha256"] != second["sha256"]
    assert len(list((tmp_path / "objects").glob("*.json"))) == 2
    (tmp_path / "objects" / (second["sha256"] + ".json")).write_bytes(b"invalid")
    with pytest.raises(DataError, match="hash"):
        archive_response(tmp_path, request, lambda: [3])


def test_full_workflow_replays_without_credentials(tmp_path, monkeypatch):
    with (ROOT / "configs/research.toml").open("rb") as stream:
        config = tomllib.load(stream)
    day = date(2024, 11, 29)
    config["market"].update(start=day, end=day, stocks=["TEST"])
    calls = []

    def bars(ticker, start, end, basis, headers):
        calls.append(ticker)
        return [
            {
                "t": datetime.combine(day, time.min, NY).isoformat(),
                "o": 1,
                "h": 1,
                "l": 1,
                "c": 1,
                "v": 0,
            }
        ]

    def actions(ticker, start, end, headers):
        assert start == day - timedelta(days=90) and end == day + timedelta(days=90)
        return [
            {
                "symbol": ticker,
                "action_type": "cash_dividends",
                "ex_date": str(day),
                "process_date": str(day + timedelta(days=30)),
            },
            {
                "symbol": ticker,
                "action_type": "cash_dividends",
                "ex_date": "2024-10-01",
                "process_date": "2024-11-29",
            },
        ]

    monkeypatch.setattr("marketdata.ingest.credentials", dict)
    monkeypatch.setattr("marketdata.ingest.fetch_bars", bars)
    monkeypatch.setattr("marketdata.ingest.fetch_actions", actions)

    def sample(_):
        return Path("synthetic-sample")

    dest = ingest(config, tmp_path, sample=sample)
    assert len(calls) == 4
    monkeypatch.setattr("marketdata.ingest.credentials", lambda: pytest.fail("unexpected HTTP"))
    assert dest == ingest(config, tmp_path, sample=sample)
    audit = json.loads((dest / "audit.json").read_text())
    assert audit["tickers"]["TEST"]["action_counts"] == {"cash_dividends": 1}
    assert len(audit["summary"]) == 2
    assert audit["missing_sessions"] == []

    def incomplete(*args):
        data, meta = get_inputs(*args)
        return data | {"all": []}, meta

    with pytest.raises(DataError, match="missing sessions"):
        ingest(config, tmp_path, sample=sample, inputs=incomplete)
    assert (tmp_path / "snapshots/latest.txt").read_text() == dest.name


def test_jumps_are_retained_and_holdout_is_structural_only():
    rows = [
        {"trading_date": date(2024, 12, 30), "close": 100, "adj_close": 100},
        {"trading_date": date(2024, 12, 31), "close": 60, "adj_close": 60},
        {"trading_date": date(2025, 1, 2), "close": 30, "adj_close": 30},
    ]
    flags = inspect_changes(rows, [], date(2025, 1, 1))
    assert len(rows) == 3 and len(flags) == 1
    assert flags[0]["raw_jump_at_least_20pct"]
    assert flags[0]["date"] == "2024-12-31"

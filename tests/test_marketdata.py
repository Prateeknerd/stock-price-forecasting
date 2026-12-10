"""All prices and volumes in this module are invented for deterministic tests."""

import json
from datetime import date, datetime, time

import duckdb
import exchange_calendars as xcals
import pyarrow.parquet as pq
import pytest

from marketdata.alpaca import NY, DataError, fetch_bars, get_page
from marketdata.queries import history, missing_sessions, summary
from marketdata.sample import WINDOWS, run_sample
from marketdata.validation import SCHEMA, validated_rows


@pytest.fixture(scope="module")
def calendar():
    return xcals.get_calendar("XNYS", start="2015", end="2026")


def bar(day, value=100):
    return {
        "t": datetime.combine(day, time.min, NY).isoformat(),
        "o": value,
        "h": value + 1,
        "l": value - 1,
        "c": value,
        "v": 100,
    }


def test_pages():
    first, last = date(2016, 1, 4), date(2016, 1, 5)
    paths = []

    def get(path, headers):
        paths.append(path)
        next_page = len(paths) == 1
        return {
            "symbol": "AAPL",
            "bars": [bar(first if next_page else last)],
            "next_page_token": "token+1" if next_page else None,
        }

    assert fetch_bars("AAPL", first, last, "all", {}, get=get) == [bar(first), bar(last)]
    assert "page_token=token%2B1" in paths[1]
    assert "feed=sip" in paths[0] and "adjustment=all" in paths[0]


@pytest.mark.parametrize(
    "response",
    [
        {"symbol": "OTHER", "bars": []},
        {"symbol": "AAPL", "bars": None},
        {"symbol": "AAPL", "bars": [], "next_page_token": "cycle"},
    ],
)
def test_bad_page(response):
    with pytest.raises(DataError):
        fetch_bars("AAPL", *WINDOWS[0], "raw", {}, get=lambda *args: response)


def test_retry_rate_limit_then_server_error():
    responses = iter([(429, {"retry-after": "7"}, b""), (503, {}, b""), (200, {}, b'{"bars": []}')])
    delays = []
    assert get_page("/x", {}, request=lambda *a: next(responses), sleep=delays.append) == {
        "bars": []
    }
    assert delays == [7, 2]


def test_auth_failure_hides_response():
    with pytest.raises(DataError, match="HTTP 403") as exc:
        get_page("/x", {}, request=lambda *args: (403, {}, b"private error detail"))
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"v": -1}, "volume"),
        ({"v": True}, "volume"),
        ({"c": None}, "close"),
        ({"o": float("nan")}, "open"),
        ({"l": 101}, "OHLC"),
        ({"h": 0}, "high"),
        ({"t": "2024-11-29"}, "timestamp"),
        ({"t": "2024-11-29T00:00:00Z"}, "timestamp"),
    ],
)
def test_bad_bar(calendar, change, expected):
    day = date(2024, 11, 29)
    with pytest.raises(DataError, match=expected):
        validated_rows("AAPL", [bar(day)], [bar(day) | change], calendar, day, day)


def test_calendar_alignment(calendar):
    day = date(2024, 11, 29)
    left = date(2024, 11, 28)
    correct = [bar(day)]
    records = validated_rows("AAPL", correct, correct, calendar, left, day)
    assert records[0]["scheduled_close"].astimezone(NY).hour == 13
    for invalid, reason in [
        ([], "missing sessions"),
        (correct * 2, "duplicate"),
        ([bar(left), *correct], "extra sessions"),
    ]:
        with pytest.raises(DataError, match=reason):
            validated_rows("AAPL", invalid, correct, calendar, left, day)


def sample_fetch(calendar):
    def fetch(ticker, start, end, adjustment, headers):
        rows = []
        for day in calendar.sessions_in_range(start, end).date:
            value = 100
            if ticker == "AAPL" and day < date(2020, 8, 31) and adjustment == "all":
                value /= 4
            if ticker == "MSFT" and day < date(2024, 11, 21) and adjustment == "all":
                value -= 0.83
            rows.append(bar(day, value))
        return rows

    return fetch


def test_sample_storage_and_reuse(tmp_path, calendar):
    path = run_sample(tmp_path, fetch=sample_fetch(calendar), auth=dict)
    data = path / "bars.parquet"
    assert pq.read_schema(data) == SCHEMA
    assert {r["ticker"] for r in summary(data)} == {"AAPL", "MSFT", "SPY"}
    assert history(data, "SPY", *WINDOWS[0]).num_rows == 3
    assert history(data, "unknown' OR 1=1 --", *WINDOWS[0]).num_rows == 0
    assert missing_sessions(data, ["SPY"], [date(2016, 1, 7)]) == [("SPY", date(2016, 1, 7))]
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["parquet_bytes"] == data.stat().st_size
    with duckdb.connect() as db:
        result = db.execute(
            "SELECT count(*), min(trading_date), max(trading_date) FROM read_parquet(?) "
            "WHERE ticker = ?",
            [str(data), "MSFT"],
        ).fetchone()
    assert result == (
        sum(len(calendar.sessions_in_range(a, b)) for a, b in WINDOWS),
        WINDOWS[0][0],
        WINDOWS[-1][-1],
    )
    assert path == run_sample(tmp_path, auth=lambda: pytest.fail("unexpected HTTP access"))
    assert path == run_sample(tmp_path, refresh=True, fetch=sample_fetch(calendar), auth=dict)
    data.write_bytes(b"corrupted")
    with pytest.raises(DataError, match="integrity"):
        run_sample(tmp_path, auth=dict)


@pytest.mark.parametrize(("symbol", "reason"), [("AAPL", "split"), ("MSFT", "dividend")])
def test_incorrect_adjustments_do_not_publish(tmp_path, calendar, symbol, reason):
    def unadjusted(ticker, start, end, adjustment, headers):
        return sample_fetch(calendar)(
            ticker, start, end, "raw" if ticker == symbol else adjustment, headers
        )

    with pytest.raises(DataError, match=reason):
        run_sample(tmp_path, fetch=unadjusted, auth=dict)
    assert not list(tmp_path.iterdir())

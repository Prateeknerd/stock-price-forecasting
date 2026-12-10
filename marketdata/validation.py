"""Validate complete pairs of raw and adjusted daily bars against exchange sessions."""

import math
from datetime import UTC, datetime, time
from numbers import Real

import pyarrow as pa

from .alpaca import NY, DataError

PRICE_FIELDS = {"o": "open", "h": "high", "l": "low", "c": "close"}
SCHEMA = pa.schema(
    [
        ("ticker", pa.string()),
        ("trading_date", pa.date32()),
        ("bar_timestamp", pa.timestamp("us", tz="UTC")),
        ("scheduled_close", pa.timestamp("us", tz="UTC")),
        ("market", pa.string()),
        ("currency", pa.string()),
        *[
            (prefix + name, pa.float64())
            for prefix in ("", "adj_")
            for name in PRICE_FIELDS.values()
        ],
        ("volume", pa.int64()),
        ("adj_volume", pa.int64()),
    ]
)


def _index(ticker, bars, prefix):
    by_session = {}
    for bar in bars:
        if not isinstance(bar, dict):
            raise DataError(f"{ticker}: malformed bar")
        try:
            stamp = datetime.fromisoformat(bar["t"])
        except (TypeError, ValueError, KeyError):
            raise DataError(f"{ticker}: missing or invalid bar timestamp") from None
        if stamp.tzinfo is None or stamp.astimezone(NY).time() != time.min:
            raise DataError(f"{ticker}: expected exchange-local midnight bar timestamp")
        day = stamp.astimezone(NY).date()
        if day in by_session:
            raise DataError(f"{ticker} {day}: duplicate {prefix or 'raw'} bar")
        row = {"bar_timestamp": stamp.astimezone(UTC)}
        for key, name in PRICE_FIELDS.items():
            n = bar.get(key)
            if isinstance(n, bool) or not isinstance(n, Real) or not math.isfinite(n) or n <= 0:
                raise DataError(f"{ticker} {day}: invalid {prefix}{name}")
            row[prefix + name] = float(n)
        if not (bar["l"] <= min(bar["o"], bar["c"]) <= max(bar["o"], bar["c"]) <= bar["h"]):
            raise DataError(f"{ticker} {day}: inconsistent {prefix}OHLC")
        v = bar.get("v")
        if type(v) is not int or not 0 <= v <= 2**63 - 1:
            raise DataError(f"{ticker} {day}: invalid {prefix}volume")
        row[prefix + "volume"] = v
        by_session[day] = row
    return by_session


def validated_rows(ticker, raw, adjusted, calendar, start, end):
    raw_by_day = _index(ticker, raw, "")
    adjusted_by_day = _index(ticker, adjusted, "adj_")
    sessions = calendar.sessions_in_range(start, end)
    expected = set(sessions.date)
    for basis, indexed in [("raw", raw_by_day), ("adjusted", adjusted_by_day)]:
        missing = sorted(expected - indexed.keys())
        extra = sorted(indexed.keys() - expected)
        if missing or extra:
            raise DataError(f"{ticker} {basis}: missing sessions {missing}, extra sessions {extra}")
    return [
        {
            "ticker": ticker,
            "trading_date": stamp.date(),
            "market": "US equity SIP",
            "currency": "USD",
            "scheduled_close": calendar.session_close(stamp).to_pydatetime(),
            **raw_by_day[stamp.date()],
            **adjusted_by_day[stamp.date()],
        }
        for stamp in sessions
    ]

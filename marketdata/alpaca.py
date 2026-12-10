"""Read-only Alpaca daily-bar client. The transport never follows redirects."""

import http.client
import json
import logging
import os
import re
import ssl
import time
from datetime import UTC, date, datetime
from datetime import time as clock_time
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

HOST = "data.alpaca.markets"
NY = ZoneInfo("America/New_York")
LOG = logging.getLogger(__name__)


class DataError(Exception):
    """A failure safe to report without credentials or provider content."""


def credentials():
    key, secret = (os.environ.get(k) for k in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"))
    if not (key and secret):
        raise DataError("Configure the Alpaca paper key pair locally before sampling.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _request(path, headers):
    connection = http.client.HTTPSConnection(HOST, timeout=30)
    try:
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        return (
            response.status,
            dict((k.lower(), v) for k, v in response.getheaders()),
            response.read(),
        )
    finally:
        connection.close()


def _retry_delay(headers, attempt):
    value = headers.get("retry-after")
    try:
        if value:
            if value.isdigit():
                return int(value)
            return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
        if "x-ratelimit-reset" in headers:
            return max(0, float(headers["x-ratelimit-reset"]) - time.time() + 1)
    except (ValueError, TypeError, OverflowError):
        pass
    return 2**attempt


def get_page(path, headers, *, request=_request, sleep=time.sleep):
    for attempt in range(4):
        try:
            status, metadata, body = request(path, headers)
        except ssl.SSLCertVerificationError:
            raise DataError("TLS certificate verification failed.") from None
        except (OSError, http.client.HTTPException):
            status, metadata = 0, {}
        if status == 200:
            try:
                result = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                raise DataError("Invalid JSON response from market data API.") from None
            if not isinstance(result, dict):
                raise DataError("Expected a JSON object from market data API.")
            return result
        if status not in {0, 408, 429, 500, 502, 503, 504} or attempt == 3:
            raise DataError(f"Market data request failed (HTTP {status or 'transport failure'}).")
        delay = _retry_delay(metadata, attempt)
        if delay > 120:
            raise DataError("Rate limit requires a longer wait. Retry after the provider reset.")
        LOG.warning(json.dumps({"event": "api_retry", "status": status, "delay_seconds": delay}))
        sleep(delay)
    raise AssertionError("unreachable")


def fetch_bars(ticker: str, start: date, end: date, adjustment: str, headers, *, get=get_page):
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", ticker):
        raise ValueError("Invalid US ticker")
    if start > end or adjustment not in {"raw", "all"}:
        raise ValueError("Invalid daily bar request")
    query = {
        "start": datetime.combine(start, clock_time.min, NY).isoformat(),
        "end": datetime.combine(end, clock_time(23, 59, 59), NY).isoformat(),
        "feed": "sip",
        "timeframe": "1Day",
        "adjustment": adjustment,
        "asof": "-",
        "sort": "asc",
        "limit": 10000,
    }
    bars = []
    for page in _pages(f"/v2/stocks/{ticker}/bars", query, headers, get):
        if page.get("symbol") != ticker or not isinstance(page.get("bars"), list):
            raise DataError(f"Invalid bars response for {ticker}.")
        bars.extend(page["bars"])
    return bars


def fetch_actions(ticker, start, end, headers, *, get=get_page):
    query = {
        "symbols": ticker,
        "start": str(start),
        "end": str(end),
        "limit": 1000,
        "sort": "asc",
        "region": "us",
        "data_quality": "complete",
    }
    actions = []
    for page in _pages("/v1/corporate-actions", query, headers, get):
        groups = page.get("corporate_actions")
        if not isinstance(groups, dict):
            raise DataError("Invalid corporate action response.")
        for kind, records in groups.items():
            if not isinstance(records, list):
                raise DataError("Invalid corporate action group.")
            for record in records:
                if not isinstance(record, dict) or ticker not in {
                    value
                    for key, value in record.items()
                    if key == "symbol" or key.endswith("_symbol")
                }:
                    raise DataError("Corporate action symbol mismatch.")
                actions.append({"action_type": kind, **record})
    return actions


def _pages(endpoint, query, headers, get):
    seen = set()
    while True:
        page = get(f"{endpoint}?{urlencode(query)}", headers)
        yield page
        token = page.get("next_page_token")
        if token is None:
            return
        if not isinstance(token, str) or not token or token in seen:
            raise DataError("Invalid or repeated pagination token.")
        seen.add(token)
        query["page_token"] = token

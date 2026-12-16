"""Small loopback-only client for the read-only forecast API."""

import json
import os
import urllib.error
import urllib.parse
import urllib.request

MAX_RESPONSE = 4 * 1024 * 1024


class APIError(Exception):
    """A safe, user-facing API error."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class APIClient:
    def __init__(self, base_url="http://127.0.0.1:8000", timeout=15):
        parsed = urllib.parse.urlsplit(base_url)
        allowed_hosts = {"127.0.0.1", "localhost", "::1"}
        if os.environ.get("FORECAST_CONTAINER_NETWORK") == "1":
            allowed_hosts.add("api")
        if (
            parsed.scheme != "http"
            or parsed.hostname not in allowed_hosts
            or parsed.username
            or parsed.password
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("API URL must be an approved local HTTP origin")
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _open(self, request):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        return opener.open(request, timeout=self.timeout)

    def request(self, path, params=None, body=None):
        if not path.startswith("/") or "?" in path or ".." in path:
            raise ValueError("Invalid API path")
        query = "?" + urllib.parse.urlencode(params) if params else ""
        payload = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.base + path + query,
            data=payload,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        )
        try:
            with self._open(request) as response:
                raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise APIError("The API response exceeded the dashboard limit.")
                value = json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise APIError("The requested forecast or explanation is unavailable.") from None
            if exc.code == 422:
                raise APIError("The API rejected the selected inputs.") from None
            raise APIError("Verified data or model artifacts are unavailable.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise APIError(
                "The local forecasting API is unavailable. Start the backend and retry."
            ) from None
        except (ValueError, UnicodeDecodeError):
            raise APIError("The API returned an invalid response.") from None
        if not isinstance(value, dict):
            raise APIError("The API returned an invalid response.")
        return value

    def rows(self, path, params):
        value = self.request(path, params)
        rows = value.get("rows")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise APIError("The API returned invalid table data.")
        return value

    def pages(self, path, params, *, max_rows=1500):
        rows, metadata = [], {}
        for offset in range(0, max_rows, 500):
            page = self.rows(path, dict(params, limit=min(500, max_rows - offset), offset=offset))
            part = page["rows"]
            rows.extend(part)
            metadata = page
            if len(part) < min(500, max_rows - offset):
                break
        return {**metadata, "rows": rows, "display_limit": max_rows}

"""Check that the container dashboard handles an unavailable API."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.api_client import APIClient, APIError

try:
    APIClient("http://api:8000").request("/health")
except APIError:
    script = Path(__file__).resolve().parents[1] / "dashboard/app.py"
    dashboard = AppTest.from_file(str(script), default_timeout=40).run()
    if dashboard.exception or not dashboard.error:
        raise SystemExit("Dashboard did not show its unavailable state") from None
    if "unavailable" not in str(dashboard.error[0].value).lower():
        raise SystemExit("Dashboard error message did not describe the unavailable API") from None
    print("Unavailable API and dashboard state handled")
else:
    raise SystemExit("Expected the API to be unavailable")

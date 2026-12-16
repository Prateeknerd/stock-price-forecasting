"""Local Streamlit entrypoint for the financial analytics dashboard."""

import os

import streamlit as st

from dashboard import views
from dashboard.api_client import APIClient, APIError

st.set_page_config(
    page_title="Financial analytics", layout="wide", initial_sidebar_state="expanded"
)
st.markdown(
    """<style>
.block-container {padding-top: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {border: 1px solid #e1e8e8; border-radius: 8px; padding: 14px;}
</style>""",
    unsafe_allow_html=True,
)
st.sidebar.title("Financial analytics")
st.sidebar.caption("Historical research dashboard")
page = st.sidebar.radio(
    "Navigate",
    [
        "Market overview",
        "Technical analysis",
        "Stock price forecasting",
        "Model comparison",
        "Historical backtesting",
        "SHAP explainability",
        "Data quality and pipeline status",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Local API · Historical data · No trading actions")
st.sidebar.caption("Read-only responses are cached for up to 45 seconds.")
base = os.environ.get("FORECAST_API_URL", "http://127.0.0.1:8000")
try:
    APIClient(base)
    {
        "Market overview": views.market,
        "Technical analysis": views.technical,
        "Stock price forecasting": views.forecasting,
        "Model comparison": views.models,
        "Historical backtesting": views.backtesting,
        "SHAP explainability": views.explainability,
        "Data quality and pipeline status": views.data_quality,
    }[page](base)
except APIError as exc:
    st.error(str(exc))
    st.info("Start the local FastAPI service, verify its artifacts, and retry.")
except (ValueError, KeyError, TypeError):
    st.error("The verified API response could not be displayed for this selection.")

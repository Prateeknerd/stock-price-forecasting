"""Seven local analytics views backed exclusively by the FastAPI client."""

from datetime import timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.api_client import APIClient, APIError
from dashboard.transforms import (
    LABELS,
    backtest,
    comparison,
    frame,
    indicator_levels,
    interval_rows,
    normalized,
    shap_rows,
)


@st.cache_data(ttl=45, show_spinner=False)
def get(base, path, params=None):
    return APIClient(base).request(path, params)


@st.cache_data(ttl=45, show_spinner=False)
def pages(base, path, params, max_rows=1500):
    return APIClient(base).pages(path, params, max_rows=max_rows)


def coverage(base):
    status = get(base, "/metadata/status")
    rows = status.get("coverage", [])
    if not rows:
        raise APIError("Verified snapshot coverage is unavailable.")
    dates = [pd.Timestamp(r["end_date"]).date() for r in rows]
    starts = [pd.Timestamp(r["start_date"]).date() for r in rows]
    return status, max(starts), min(dates)


def date_controls(base):
    status, earliest, latest = coverage(base)
    default_start = max(earliest, latest - timedelta(days=730))
    left, right = st.columns(2)
    with left:
        start = st.date_input(
            "Start date", value=default_start, min_value=earliest, max_value=latest
        )
    with right:
        end = st.date_input("End date", value=latest, min_value=earliest, max_value=latest)
    if start > end or (end - start).days > 3660:
        st.warning("Choose an ordered range of at most ten years.")
        st.stop()
    return status, start, end


def history(base, ticker, start, end):
    return pages(base, "/market/history", {"ticker": ticker, "start": str(start), "end": str(end)})


def show_chart(fig):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=10, r=10, t=42, b=10),
        legend_title_text="",
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")


def market(base):
    st.title("Market overview")
    st.caption("Historical observations, not a live market feed. Prices are in USD.")
    ticker = st.selectbox("Stock", ["AAPL", "MSFT"])
    status, start, end = date_controls(base)
    with st.spinner("Loading verified market history…"):
        selected = history(base, ticker, start, end)
        data = normalized(frame(selected.get("rows", [])))
    if data.empty:
        st.info("No historical observations are available for this range.")
        return
    a, b, c = st.columns(3)
    a.metric("Last adjusted close", f"${data.adj_close.iloc[-1]:,.2f}")
    b.metric("Last session shown", str(data.trading_date.iloc[-1].date()))
    c.metric("Sessions shown", f"{len(data):,}")
    last_session = pd.Timestamp(status["coverage"][0]["end_date"]).date()
    st.caption(
        f"Source: Alpaca SIP frozen snapshot · Last available session: {last_session} · "
        "Retrospective adjusted data; publication time unverified."
    )
    if len(data) >= selected.get("display_limit", 1500):
        st.info(
            "The chart is limited to the first 1,500 sessions. Narrow the range for later dates."
        )
    fig = go.Figure(
        go.Scatter(
            x=data.trading_date,
            y=data.adj_close,
            name="Adjusted close",
            line=dict(color="#176a78", width=2),
        )
    )
    fig.update_layout(title="Adjusted closing price", yaxis_title="USD")
    show_chart(fig)
    raw = go.Figure(
        go.Candlestick(
            x=data.trading_date,
            open=data.open,
            high=data.high,
            low=data.low,
            close=data.close,
            name="Raw OHLC",
        )
    )
    raw.update_layout(
        title="Raw daily candlesticks", yaxis_title="USD", xaxis_rangeslider_visible=False
    )
    show_chart(raw)
    vol = px.bar(
        data,
        x="trading_date",
        y="volume",
        title="Raw trading volume",
        labels={"volume": "Shares", "trading_date": "Session"},
    )
    show_chart(vol)
    returns = px.line(
        data,
        x="trading_date",
        y="daily_return",
        title="Adjusted daily return",
        labels={"daily_return": "Return (%)", "trading_date": "Session"},
    )
    show_chart(returns)
    comparisons = []
    for symbol in ("AAPL", "MSFT", "SPY"):
        other = normalized(frame(history(base, symbol, start, end).get("rows", [])))
        if not other.empty:
            other["symbol"] = symbol
            comparisons.append(other)
    if comparisons:
        fig = px.line(
            pd.concat(comparisons),
            x="trading_date",
            y="normalized",
            color="symbol",
            title="Normalized adjusted performance",
            labels={"normalized": "First available session = 100", "trading_date": "Session"},
        )
        show_chart(fig)


def technical(base):
    st.title("Technical analysis")
    st.caption("Indicators describe past prices; they are not guaranteed predictive signals.")
    ticker = st.selectbox("Stock", ["AAPL", "MSFT"])
    _, start, end = date_controls(base)
    choice = st.multiselect(
        "Indicators",
        ["SMA", "EMA", "RSI", "MACD", "Bollinger Bands", "Volatility", "Historical returns"],
        default=["SMA", "Bollinger Bands", "RSI"],
    )
    with st.spinner("Loading verified indicators…"):
        prices = frame(history(base, ticker, start, end).get("rows", []))
        values = frame(
            pages(
                base, "/market/indicators", {"ticker": ticker, "start": str(start), "end": str(end)}
            ).get("rows", [])
        )
    if prices.empty or values.empty:
        st.info("Indicators are unavailable for this selection.")
        return
    data = indicator_levels(prices, values)
    price_fig = go.Figure(
        go.Scatter(
            x=data.trading_date, y=data.adj_close, name="Adjusted close", line=dict(color="#176a78")
        )
    )
    overlays = {
        "SMA": [("price_sma_5_level", "SMA 5"), ("price_sma_20_level", "SMA 20")],
        "EMA": [("price_ema_12_level", "EMA 12"), ("price_ema_26_level", "EMA 26")],
        "Bollinger Bands": [("bollinger_upper", "Upper band"), ("bollinger_lower", "Lower band")],
    }
    for kind in choice:
        for column, label in overlays.get(kind, []):
            if column in data:
                price_fig.add_scatter(x=data.trading_date, y=data[column], name=label)
    price_fig.update_layout(title="Price and selected overlays", yaxis_title="Adjusted USD")
    show_chart(price_fig)
    st.caption(
        "Moving averages and bands are displayed from API ratios and width; "
        "warm-up values remain unavailable."
    )
    chart_groups = {
        "RSI": (["rsi_14"], "RSI (14 sessions)"),
        "MACD": (["macd_relative", "macd_signal_relative"], "MACD and signal relative to price"),
        "Volatility": (["volatility_20", "volatility_60"], "Annualized rolling volatility"),
        "Historical returns": (["daily_return"], "Adjusted daily return (%)"),
    }
    data = normalized(data)
    for name in choice:
        if name in chart_groups:
            columns, title = chart_groups[name]
            show_chart(
                px.line(
                    data,
                    x="trading_date",
                    y=columns,
                    title=title,
                    labels={"value": "Value", "trading_date": "Session"},
                )
            )


def choose_model(label="Model", options=None, key=None):
    options = options or list(LABELS)
    index = options.index("mean") if "mean" in options else 0
    return st.selectbox(label, options, index=index, format_func=lambda x: LABELS[x], key=key)


def forecasting(base):
    st.title("Stock price forecasting")
    st.caption("Forecasts are research outputs. They are not live prices or investment advice.")
    a, b, c = st.columns(3)
    ticker = a.selectbox("Stock", ["AAPL", "MSFT"])
    model = b.selectbox(
        "Model", list(LABELS), index=list(LABELS).index("mean"), format_func=lambda x: LABELS[x]
    )
    horizon = c.selectbox("Horizon (trading sessions)", [1, 5, 20])
    options = get(
        base, "/forecast/origins", {"ticker": ticker, "model": model, "horizon": horizon}
    ).get("origins", [])
    if not options:
        st.info("No verified forecast origins are available for this selection.")
        return
    labels = {item["origin"]: item["kind"] for item in options}
    origin = st.selectbox(
        "Available forecast origin",
        list(labels),
        format_func=lambda x: f"{x} · {labels[x].replace('_', ' ')}",
    )
    selection = (base, ticker, model, horizon, origin)
    if st.button("Load forecast", type="primary"):
        with st.spinner("Requesting forecast…"):
            result = APIClient(base).request(
                "/forecast",
                body={"ticker": ticker, "model": model, "horizon": horizon, "origin": origin},
            )
        st.session_state["forecast_selection"] = selection
        st.session_state["forecast_response"] = result
    if st.session_state.get("forecast_selection") != selection:
        st.info("Choose a verified origin and load its forecast.")
        return
    result = st.session_state["forecast_response"]
    st.caption("Forecast retained in this session; select Load forecast to refresh it.")
    for key in (
        "predicted_return",
        "predicted_price",
        "origin_price",
        "forecast_kind",
        "model_version",
        "snapshot",
    ):
        if key not in result:
            raise APIError("The forecast response is incomplete.")
    a, b, c = st.columns(3)
    a.metric("Adjusted reference price", f"${result['origin_price']:,.2f}")
    b.metric("Predicted cumulative log return", f"{result['predicted_return']:.4%}")
    c.metric("Implied adjusted future price", f"${result['predicted_price']:,.2f}")
    st.caption(
        f"{result['forecast_kind'].replace('_', ' ')} · Origin {result['origin']} · "
        f"{horizon} sessions · {LABELS[model]}"
    )
    st.caption(
        f"Model {result['model_version']} · Snapshot {result['snapshot']} · "
        f"Generated {result.get('generated_utc') or 'time not recorded'}"
    )
    intervals = interval_rows(result)
    if intervals.empty:
        st.info("Verified intervals are unavailable for this historical forecast.")
    else:
        level = st.selectbox(
            "Nominal interval coverage",
            intervals.coverage.tolist(),
            index=min(1, len(intervals) - 1),
            format_func=lambda x: f"{x:.0%}",
        )
        interval = intervals[intervals.coverage == level].iloc[0]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[interval.lower, interval.upper],
                y=["Interval", "Interval"],
                mode="lines+markers",
                line=dict(color="#688d98", width=5),
                name=f"{level:.0%} interval",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[result["predicted_price"]],
                y=["Interval"],
                mode="markers",
                marker=dict(color="#c55a3a", size=13),
                name="Point forecast",
            )
        )
        fig.update_layout(
            title="Adjusted-price forecast interval", xaxis_title="Adjusted USD", yaxis_title=""
        )
        show_chart(fig)
        st.caption(
            f"Lower ${interval.lower:,.2f} · Upper ${interval.upper:,.2f} · "
            f"Calibration {result.get('calibration_sha256', 'unavailable')}"
        )
        st.warning(
            "Intervals are not guaranteed future price ranges. Nominal 90% optimized LightGBM "
            "intervals covered about 85% in the supplementary 2025 evaluation."
        )
    st.caption(result.get("freshness", "Data availability not established."))


def models(base):
    st.title("Model comparison")
    st.caption(
        "Historical evaluation; lower errors are better. The mean model's small observed "
        "advantage was not statistically established."
    )
    a, b, c = st.columns(3)
    period = a.selectbox(
        "Evaluation period",
        ["test_2025_frozen", "validation_2022_2024"],
        format_func=lambda x: (
            "Frozen 2025 test" if x.startswith("test") else "2022–2024 validation"
        ),
    )
    ticker = b.selectbox("Stock", ["All", "AAPL", "MSFT"])
    horizon = c.selectbox(
        "Horizon",
        ["All", "1", "5", "20"],
        format_func=lambda x: "All horizons" if x == "All" else f"{x} sessions",
    )
    response = get(base, "/models/compare")
    result = comparison(response.get("rows", []), period, ticker, horizon)
    if result.empty:
        st.info("No model comparison is available for this selection.")
        return
    st.caption(
        "When all stocks and horizons are selected, each of the six stock–horizon cells "
        "receives equal weight."
    )
    display = result[
        [
            "model_label",
            "return_mae",
            "return_rmse",
            "price_mae",
            "price_rmse",
            "directional_accuracy",
            "relative_mae_improvement",
        ]
    ].copy()
    display.columns = [
        "Model",
        "Return MAE",
        "Return RMSE",
        "Price MAE",
        "Price RMSE",
        "Directional accuracy",
        "Improvement vs zero",
    ]
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Directional accuracy": st.column_config.NumberColumn(format="%.2f"),
            "Improvement vs zero": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    chart = result.assign(improvement_pct=result.relative_mae_improvement * 100)
    show_chart(
        px.bar(
            chart,
            x="improvement_pct",
            y="model_label",
            orientation="h",
            title="Relative MAE improvement against zero return",
            labels={"improvement_pct": "Improvement (%)", "model_label": "Model"},
            color="improvement_pct",
            color_continuous_scale="Tealrose",
        )
    )


def backtesting(base):
    st.title("Historical backtesting")
    st.caption(
        "These are saved forecast errors, not realized investment returns or trading performance."
    )
    a, b, c = st.columns(3)
    ticker = a.selectbox("Stock", ["AAPL", "MSFT"])
    model = b.selectbox(
        "Model", list(LABELS), index=list(LABELS).index("mean"), format_func=lambda x: LABELS[x]
    )
    horizon = c.selectbox("Horizon (trading sessions)", [1, 5, 20])
    _, start, end = date_controls(base)
    page = st.number_input("Page", min_value=1, max_value=500, value=1, step=1)
    response = get(
        base,
        "/backtest/results",
        {
            "ticker": ticker,
            "model": model,
            "horizon": horizon,
            "start": str(start),
            "end": str(end),
            "limit": 200,
            "offset": int(page - 1) * 200,
        },
    )
    data = backtest(response.get("rows", []))
    st.caption(
        f"{response.get('count', 0):,} matching observations · up to 200 per page · "
        "20-observation rolling MAE resets at each page."
    )
    if data.empty:
        st.info("No backtest observations are available on this page.")
        return
    show_chart(
        px.line(
            data,
            x="trading_date",
            y=["actual_return", "predicted_return"],
            title="Actual and predicted cumulative log return",
        )
    )
    show_chart(
        px.line(
            data,
            x="trading_date",
            y=["actual_price", "predicted_price"],
            title="Actual and implied adjusted price",
        )
    )
    show_chart(
        px.bar(data, x="trading_date", y="error", color="period", title="Forecast return error")
    )
    show_chart(
        px.line(
            data,
            x="trading_date",
            y="rolling_mae",
            title="Rolling absolute return error (20 observations)",
        )
    )
    if st.checkbox("Show full-period error by horizon"):
        table = pd.DataFrame(get(base, "/models/compare").get("rows", []))
        table = table[(table.ticker == ticker) & (table.model == model)]
        if not table.empty:
            st.caption(
                "Full frozen validation/test periods, not restricted to the page's date range."
            )
            show_chart(
                px.bar(
                    table,
                    x="horizon",
                    y="return_mae",
                    color="period",
                    barmode="group",
                    title="Return MAE by horizon",
                )
            )


def explainability(base):
    st.title("SHAP explainability")
    st.caption(
        "Contributions describe a model prediction, not a causal effect on stock prices. "
        "Correlated indicators can share attribution."
    )
    a, b, c = st.columns(3)
    ticker = a.selectbox("Stock", ["AAPL", "MSFT"])
    model = b.selectbox(
        "Optimized tree",
        ["optimized_xgboost", "optimized_lightgbm"],
        format_func=lambda x: LABELS[x],
    )
    horizon = c.selectbox("Horizon (trading sessions)", [1, 5, 20])
    params = {"ticker": ticker, "model": model, "horizon": horizon}
    origins = get(base, "/explainability/origins", params).get("origins", [])
    if not origins:
        st.info("No verified explanations are available for this selection.")
        return
    origin = st.selectbox("Available historical origin", sorted(origins, reverse=True))
    response = get(base, "/explainability", dict(params, origin=origin))
    contributions = shap_rows(response)
    if contributions.empty:
        st.info("The explanation has no feature contributions.")
        return
    a, b = st.columns(2)
    a.metric("Base model output", f"{response['base']:.5f}")
    b.metric("Predicted cumulative log return", f"{response['prediction']:.5f}")
    st.caption(
        "Retrospective in-sample explanation of a final model; "
        "not an out-of-sample historical prediction."
    )
    top = (
        contributions.assign(magnitude=lambda x: x.shap_value.abs())
        .nlargest(15, "magnitude")
        .sort_values("shap_value")
    )
    show_chart(
        px.bar(
            top,
            x="shap_value",
            y="feature",
            orientation="h",
            title="Largest contributions to this prediction",
            color="shap_value",
            color_continuous_scale="Tealrose",
        )
    )
    st.dataframe(
        contributions.sort_values("shap_value", key=lambda x: x.abs(), ascending=False),
        hide_index=True,
        width="stretch",
    )


def data_quality(base):
    st.title("Data quality and pipeline status")
    with st.spinner("Checking verified artifacts…"):
        health = get(base, "/health")
        status = get(base, "/metadata/status")
    a, b, c = st.columns(3)
    a.metric("API", health.get("status", "unavailable"))
    b.metric("Model readiness", health.get("model_readiness", "unavailable"))
    c.metric("Verified model artifacts", status.get("models_verified", 0))
    st.subheader("Frozen dataset coverage")
    st.dataframe(status.get("coverage", []), hide_index=True, width="stretch")
    st.caption(
        f"Snapshot {status.get('snapshot', 'unavailable')} · "
        f"{status.get('freshness', 'Freshness unavailable')}"
    )
    st.caption(status.get("validation", "Validation status unavailable"))
    st.subheader("Latest verified pipeline run")
    latest = status.get("latest_pipeline_run")
    if not latest:
        st.info("No completed verified pipeline run is available.")
    else:
        st.json(latest, expanded=False)
    st.warning(
        "Provider corporate-action completeness and historical publication timestamps "
        "cannot be independently established."
    )

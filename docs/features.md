# Financial feature engineering

The pipeline operates on the 2016–2021 training period and a frozen Alpaca snapshot. Run from the repository root after `uv sync --locked`.

```powershell
uv run --locked python -m src.features.pipeline
```

It verifies the original snapshot and reuses Phase 3's reconciled SPY adjusted close. The same correction ratio is applied to SPY adjusted highs and lows. Other adjusted OHLC and split-adjusted volume come from the provider. The 2020 AAPL split makes raw volume discontinuous. Adjusted volume uses the provider's retrospective split factors and may incorporate later corporate actions. Prices are also retrospectively adjusted. These features are reproducible from this snapshot and are not a proven point-in-time reconstruction.

The origin is after session t's stock and SPY daily bars are available, with the next-session 08:00 New York cutoff from the research protocol. No future bars enter predictors. All rolling windows are trailing, with complete windows required. Input dates must match the full XNYS session index per ticker and missing OHLCV fails validation. Zero volume is permitted, but division by zero yields null. Missing warm-up values remain null and no backward fill or imputation occurs. Infinite computed values become null. Rolling models must separately fit any learned transforms on training data only.

## Feature dictionary

Let P be adjusted close, H and L adjusted high and low, V split-adjusted volume, and r(t)=ln(P(t)/P(t-1)). w is a configured trailing session count. Ratios are unitless except RSI, volatility and calendar values.

| Column or family | Definition |
| --- | --- |
| return_0 | r(t), observed through the origin close |
| return_lag_1, 2, 5, 10, 20 | r(t-k) |
| return_sum_w, return_mean_w | Sum and arithmetic mean of the last w log returns, w = 5, 10, 20, 50 by default |
| price_sma_w | P(t) / mean of the last w closes − 1 |
| price_ema_12, price_ema_26 | P(t) / recursively seeded EMA(span) − 1, alpha = 2/(span+1), with span observations required |
| sma_5_20_ratio | SMA(5) / SMA(20) − 1 |
| macd_relative | (EMA12 − EMA26) / P(t) |
| macd_signal_relative | EMA9 of the MACD line divided by P(t), nine non-null MACD values required |
| roc_10 | P(t) / P(t−10) − 1 |
| rsi_14 | 100 × mean positive price change / (mean gain + mean loss), over 14 changes. This uses simple rolling averages, with a flat window set to 50. |
| volatility_20, volatility_60 | Sample standard deviation of trailing daily log returns × √252 |
| atr_14_relative | Simple mean of 14 true ranges divided by P(t). True range is max(H−L, abs(H−previous close), abs(L−previous close)). |
| bollinger_width_20 | 4 × population standard deviation of 20 closes / SMA20 |
| volume_change | V(t)/V(t−1) − 1 |
| volume_ratio_5, volume_ratio_20 | V(t) / trailing mean V |
| spy_return, spy_return_20 | Same-session SPY log return and trailing 20-session sum |
| relative_return_20 | Stock trailing 20-session sum minus SPY trailing 20-session sum |
| market_corr_60 | Pearson correlation of stock and SPY daily log returns over 60 sessions |
| day_of_week, month, quarter | Exchange-session calendar fields. Weekday uses Monday=0. |

The sum and mean return pairs are exactly proportional. They are retained because both were requested and should be considered together during later feature selection. OBV was omitted because its arbitrary starting level and cumulative dependence add little beyond the initial volume ratios.

## Targets and splits

`target_h = ln(P(t+h)/P(t))` is built on a complete session index. Horizons default to 1, 5 and 20 sessions. An endpoint and all intermediate prices must exist. Maturity must be strictly before the period's exclusive end. Features and targets are separate Parquet files keyed by ticker and session. The present command creates training data only and purges labels maturing on or after 2022-01-01. The target API accepts other exclusive boundaries, including each validation fold boundary and 2025-01-01. Later validation assembly must set those boundaries explicitly and preserve trailing history from earlier periods.

## Inspection

The versioned configuration specifies moving-average windows. Stock universe and horizons come from `configs/research.toml`. Outputs under ignored `data/features/training-v1` have content-hash filenames and a manifest with source, correction and output hashes. Reruns with identical inputs reproduce the same files. All numeric predictor columns are float64, ticker is string and dates are timestamps.

DuckDB queries accept bound file paths. The `coverage` and `distribution` functions in `src/features/queries.py` execute queries like:

```sql
SELECT ticker, count(*) AS sessions, count(volatility_60) AS valid_volatility,
       count(market_corr_60) AS valid_market_correlations
FROM read_parquet(?) GROUP BY ticker ORDER BY ticker;

SELECT min(rsi_14), median(rsi_14), max(rsi_14),
       quantile_cont(volatility_20, 0.95)
FROM read_parquet(?) WHERE ticker = ?;
```

The verified training run has 39 predictors, 1,511 origin rows per stock, and 1,451 complete predictor rows per stock. The first complete row is 2016-03-31, after 60 return observations. Available labels per stock are 1,510, 1,506 and 1,491 for horizons 1, 5 and 20. Zero infinities were found. RSI ranged from 3.10 to 99.19. The largest absolute volume-change value was 3.87 and the largest volume ratio was 4.15. These are retained observations, not automatically removed outliers. Return sums and means have absolute correlation 1 by construction. This descriptive audit establishes no predictive importance.

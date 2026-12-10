# Forecast and evaluation protocol

## Forecast origin and target

Let t denote a completed US trading session. Use the latest complete stock and SPY daily bars for t only after both are available. For historical evaluation, set the decision cutoff at 08:00 America/New_York on the next trading session and restrict all inputs to sessions through t. This gives a daily aggregate time to settle, including on half days. Skip an origin if required inputs are unavailable by the cutoff. Historical snapshots alone cannot verify original arrival times. Record that assumption, then log arrival timestamps for prospective forecasts.

Let C(t) be the vendor's raw daily close in USD and A(t) its positive, corporate-action-adjusted close in a **single snapshot**. The raw close reflects the vendor's bar construction and may differ from the listing exchange's official auction price. For h in {1, 5, 20} exchange sessions:

| Quantity | Definition |
| --- | --- |
| One-session simple adjusted return | A(t) / A(t−1) − 1 |
| One-session adjusted log return | ln[A(t) / A(t−1)] |
| Direct target | y(t,h) = ln[A(t+h) / A(t)], the sum of the next h one-session log returns |
| Predicted cumulative simple return | exp(ŷ(t,h)) − 1 |
| Implied future adjusted level | Â(t+h) = A(t) × exp(ŷ(t,h)) |
| Naive forecast | ŷ(t,h) = 0, so Â(t+h) = A(t) |

t+h means h steps in the exchange schedule. Reindex to expected sessions before making labels. Dropping a missing row and shifting by h rows would silently change the target. Require origin and endpoint prices and audit any missing intermediate observation. Trim origins whose outcome lies beyond the approved period.

Adjusted levels have the snapshot's split and distribution convention. Converting an adjusted-return forecast to a future as-traded close would require the future adjustment factor. Price errors therefore compare levels on the same adjusted basis. The exponential transform gives an implied level and does not generally estimate the conditional mean future price.

## Walk-forward design

| Stage | Forecast origins / history | Fit and evaluation rules |
| --- | --- | --- |
| Initial training | 2016–2021 | Use eligible sessions and matured labels. Fit all learned transforms inside the training window. |
| Validation | Three annual folds, 2022, 2023, 2024 | Expand training through the preceding year, refit before the first origin of each calendar year and issue daily forecasts with fixed parameters throughout that year. |
| Final test | 2025 | Lock the feature set, tuning budget, hyperparameters, baselines, refit schedule, eligibility, scoring and uncertainty policy. Refit once using eligible pre-2025 history and generate daily forecasts throughout 2025. |

Use identical calendar boundaries for both stocks, including if a pooled model is later tested. At a boundary with first evaluation session v, retain training origin u only when **session(u+h) < v**. Apply the same rule to preprocessing inputs with learned labels, tuning, early stopping and calibration. For joint outputs, purge using the largest horizon. No random temporal splits. Score each fold only on origins whose outcome matures inside that fold. Carry earlier history forward for lookbacks. Log losses of observations to warm-up, missing data, purging and endpoint censoring.

Start with separate direct models per stock and horizon. Build trailing lags, rolling volatility, market-relative returns and volume changes inside ticker groups. Benchmark features use the latest eligible SPY session. Prefer action-invariant ratios to absolute back-adjusted levels. Record the snapshot used for every result. A later revision can alter past inputs even in a correctly ordered backtest. Add future-perturbation, ticker-boundary and corporate-action tests in the feature phase.

## Model comparison

Use zero return and h times the training-only mean daily log return as baselines. Ridge tests whether a small linear feature set adds value. Compare on the intersection of eligible origins within each stock, horizon and fold. Report intersection size and coverage before dropping any observations.

Primary score is mean absolute error in cumulative log-return units. For each stock and horizon, select model settings by mean validation-fold MAE, weighting each fold equally. Report improvement as 1 − MAE(model) / MAE(naive) when the denominator is positive. For an overall descriptive comparison, average these relative improvements with equal weight across the six stock–horizon pairs. Keep each pair visible.

Report return and adjusted-price RMSE and MAE, price MASE using the training-only mean absolute one-session adjusted price change when positive, and directional accuracy with a separate count of flat forecasts. Define a sign match as equality of signs including zero. A zero-return prediction only matches a realized flat return. Compare raw price errors within an asset. Record fit duration, batch size for latency measurement, inference latency and serialized artifact size.

Later phases will estimate uncertainty using matured out-of-sample residuals separated by horizon. Freeze calibration rules on validation data, then measure empirical coverage and width by horizon and volatility regime. Use contiguous session blocks for paired error comparisons, preserving both stocks on the same sampled dates. Check sensitivity to block lengths at least as long as the horizon and longer if dependence persists. The small holdout limits precision. Report negative improvements directly.

The backtest measures forecast quality. A strategy simulator is outside the minimum scope. Use training data for stationarity diagnostics, regime thresholds and indicator design. ADF/KPSS outcomes and strong price-level fit alone provide no evidence of out-of-sample predictive skill.

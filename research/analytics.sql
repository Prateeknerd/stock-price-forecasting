-- Run each query on the training-only Parquet through the session_returns view.
-- Monthly volume is shares per session. Realized volatility is sqrt(sum r²)
-- over the month, with a separate annualized sample-SD estimate for comparison.
SELECT ticker, date_trunc('month', trading_date)::DATE AS month,
       count(*) AS sessions, count(r) AS return_sessions, avg(volume) AS mean_daily_shares,
       sqrt(sum(r*r)) AS monthly_realized_vol, stddev_samp(r)*sqrt(252) AS annualized_sd
FROM session_returns GROUP BY ticker, month ORDER BY month, ticker;

SELECT ticker, count(*) AS sessions, count(r) AS return_sessions,
       avg(r) AS avg_log_return, median(r) AS median_log_return,
       stddev_samp(r) AS daily_sd, quantile_cont(r, 0.05) AS p05,
       quantile_cont(r, 0.95) AS p95
FROM session_returns GROUP BY ticker ORDER BY ticker;

SELECT s.ticker, count(s.r) AS paired_returns, corr(s.r,b.r) AS correlation,
       avg(s.r-b.r) AS mean_daily_log_spread
FROM session_returns s JOIN session_returns b USING (trading_date)
WHERE b.ticker='SPY' AND s.ticker<>'SPY' AND s.r IS NOT NULL AND b.r IS NOT NULL
GROUP BY s.ticker ORDER BY s.ticker;

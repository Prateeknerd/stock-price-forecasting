# Alpaca historical sample audit

## Access and credentials

Alpaca describes free paper accounts for individuals globally. Its Basic plan lists US equities history since 2016 and a 200-request-per-minute historical rate limit. The historical API FAQ permits delayed SIP queries when the requested end is at least 15 minutes old. Specify the SIP feed explicitly. Live Basic equity data comes from IEX. A paper key ID and secret authenticate requests to the market-data host. Account-specific entitlement and per-symbol coverage require an authenticated sample. [Paper accounts](https://docs.alpaca.markets/us/docs/paper-trading) · [Plan limits](https://docs.alpaca.markets/us/docs/about-market-data-api) · [Authentication and SIP access](https://docs.alpaca.markets/us/docs/market-data-faq)

1. Select your personal paper account in the [Alpaca dashboard](https://app.alpaca.markets) and generate a paper key pair.
2. Set `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` as local environment variables, or save both assignments in the Git-ignored `.env.local` in the repository root. Enter the values locally in an editor. Keep credentials out of notebook cells, command-line arguments and terminal output.
3. With uv installed, run the sample command from the repository root. Omit the env-file option when using existing process environment variables.

```sh
uv run --locked --env-file .env.local python -m marketdata.sample
```

The client queries daily bars for AAPL, MSFT and SPY with `adjustment=raw` and `adjustment=all` separately. The latter incorporates splits, dividends and spin-offs. `asof=-` requests the literal ticker symbols. The program checks every response page and retries transient failures with bounded backoff and provider rate-limit headers. Authentication and entitlement failures stop the run. [Bar API](https://docs.alpaca.markets/us/reference/stockbarsingle-1)

## What the samples establish

| US session-date window | Verification |
| --- | --- |
| Jan 4–6, 2016 | Historical entitlement near the requested start and ordinary sessions for all three symbols |
| Aug 27–Sep 1, 2020 | Compare the change in AAPL's adjusted/raw close factor across Aug 28 and Aug 31 to the declared 4-for-1 split, with 0.1% relative tolerance. [Apple split history](https://investor.apple.com/dividend-history/default.aspx) |
| Nov 19–29, 2024 | On MSFT's Nov 21 ex-date, compare the implied cash adjustment to the declared $0.83 per share. If F = adjusted close / raw close, the implied amount is prior raw close × (1 − F_before / F_after). Allow five cents for rounded prices and differences in reference closes. Check absence of Thanksgiving bars and attach the exchange's scheduled close to the Nov 29 half-day. [Microsoft declaration](https://news.microsoft.com/source/2024/09/16/microsoft-announces-quarterly-dividend-increase-and-new-share-repurchase-program-3/) |
| Dec 29–31, 2025 | Structural coverage near the requested endpoint. Holdout returns and predictive relationships stay out of this audit. |

The importer checks expected sessions independently for each price basis, timezone-aware bar labels, unique ticker/session keys, positive finite OHLC, consistent high/low bounds and integral nonnegative volume. A failure stops snapshot creation. Currency and market are the requested US equity universe's USD and SIP metadata. Listing exchange is a separate field requiring a security-master reference. `scheduled_close` describes the exchange schedule. The daily bar's timestamp is a date label and cannot establish when the bar or its corrections reached subscribers. The protocol assumes availability by 08:00 New York time on the next session.

## Private storage and SQL

Successful samples are stored under `data/samples/<content hash>/`. Each contains retained JSON bar records from both requests, a Zstandard-compressed Parquet file, and a JSON manifest with the request plan, UTC retrieval time, row counts, missing/duplicate/null checks, corporate-action checks, byte size and SHA-256 hashes. A request-specific pointer enables offline reuse after hash verification. Add `--refresh` to retrieve the same sample again and detect revisions. Only fully validated bundles receive a current pointer.

| Parquet columns | Types and meaning |
| --- | --- |
| ticker, trading_date | String and Arrow date32. One row per instrument and exchange session. |
| bar_timestamp, scheduled_close | Microsecond UTC timestamps for the source date label and scheduled end of the session. |
| open, high, low, close, volume | Raw OHLC float64 and raw int64 share volume. |
| adj_open, adj_high, adj_low, adj_close, adj_volume | Corresponding provider-adjusted fields, with the same types. |
| market, currency | Strings describing the consolidated US market feed and the USD convention. |

DuckDB reads Parquet directly. The following SQL accepts a local file path and, for the second query, a ticker and two session dates as bound parameters. The Python data access functions in `marketdata/queries.py` also expose missing-session checks using an anti-join with the expected calendar.

```sql
SELECT ticker, count(*) AS observations, min(trading_date), max(trading_date)
FROM read_parquet(?) GROUP BY ticker ORDER BY ticker;

SELECT trading_date, open, high, low, close, volume, adj_close
FROM read_parquet(?)
WHERE ticker = ? AND trading_date BETWEEN ? AND ?
ORDER BY trading_date;
```

The offline test suite exercises pagination, malformed responses, retries, calendar gaps, OHLC failures, split/dividend consistency, Parquet types, SQL reads and cache integrity with synthetic fixtures. It produces no evidence about actual Alpaca coverage. Provider terms restrict redistribution. Keep price-bearing files, logs, charts and reports in local private storage. [Alpaca terms](https://files.alpaca.markets/disclosures/library/TermsAndConditions.pdf)

Authenticated samples succeeded for all three symbols, with 18 sessions each. Both issuer checks passed and calendar reconciliation found no missing or duplicate sessions. See the [full dataset audit](ingestion.md) for actual ten-year coverage, discrepancies and hashes.

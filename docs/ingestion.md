# Historical ingestion and dataset audit

## Reproduce the snapshot

Run these commands from the repository root with the pinned uv environment. The sample command verifies historical SIP entitlement, session coverage and issuer action checks. The ingestion command verifies the sample bundle before requesting full history. A first run needs locally configured paper-account credentials. [Credential setup and sample design](sample-audit.md)

```sh
uv sync --locked
uv run --locked --env-file .env.local python -m marketdata.sample
uv run --locked --env-file .env.local python -m marketdata.ingest
```

To replay from the private cache, run `uv run --locked python -m marketdata.ingest`. The verified replay reproduced the same snapshot twice with network access disabled in the process. To check for vendor revisions, add `--refresh` to the sample and ingestion commands. To change the universe or inclusive date range, copy the research TOML file, edit the market settings and pass `--config path/to/config.toml` to ingestion. The benchmark is included once. The sample uses its fixed historical control windows.

### Files and schema

| Local path under `data/` | Contents |
| --- | --- |
| `samples/<hash>/` | Small authenticated sample, original bar records, Parquet and verification manifest |
| `raw/objects/<sha256>.json` | Immutable canonicalized records for each ticker, price basis or action response. Pagination is assembled before hashing. |
| `raw/requests/` | Atomic pointers with request parameters, retrieval time and response hashes. A retry can reuse completed requests. |
| `snapshots/<hash>/bars.parquet` | One Zstandard-compressed, typed Arrow table sorted by ticker and session. See the [schema](sample-audit.md). |
| `snapshots/<hash>/audit.json` | Per-ticker coverage, missing sessions, duplicate and null checks, action observations and flagged sessions |
| `snapshots/<hash>/manifest.json` | Plan, sample identity, calendar version, exact source hashes and retrieval times, output hashes and sizes |
| `snapshots/latest.txt` | Identity of the most recently verified historical snapshot |

The pipeline validates and joins separate raw and adjusted requests by ticker and exchange-local session date. It verifies the stored Parquet with DuckDB before atomically updating the latest pointer. A failed audit preserves the previous pointer. Every data-bearing path above is Git-ignored.

### Validation and adjustment policy

The calendar supplies expected sessions and scheduled close times including shortened days. The data client treats a missing timestamp, missing session, duplicate, nonfinite/nonpositive price, inconsistent OHLC, invalid volume or off-calendar row as an error. It never fills missing prices. The merged table uses the US equity market and USD from the configured universe. The bars endpoint does not supply historical security-master currency or primary listing venue. Verify those separately before expanding beyond the initial universe.

The action query extends its process-date bounds by 90 calendar days on each side, capped at retrieval day. The audit retains actions by ex-date, then effective date, then process date if both are unavailable. This recovered SPY's December 19, 2025 distribution, processed January 30, 2026. The finite buffer cannot guarantee action completeness. Raw records retain participants' roles, including the acquirer and acquiree in a merger. [Alpaca corporate-action API](https://docs.alpaca.markets/us/reference/corporateactions-1)

For each adjacent session, compare the change in the ratio of adjusted close to raw close against five basis points. Attach reported events on the same ex-date. Before the holdout, flag raw close changes of at least 20% for review. These thresholds identify cases for investigation. Every structurally valid observation is retained. The 2025 audit covers schema, calendar and corporate-action consistency. The vendor cannot establish when all bars or revisions were available at the historical forecast origin.

## Verified snapshot · December 10, 2026

| Instrument | Actual first session | Actual last session | Expected | Stored | Missing sessions | Duplicate sessions | Rows with missing required fields |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AAPL | 2016-01-04 | 2025-12-31 | 2,514 | 2,514 | 0 | 0 | 0 |
| MSFT | 2016-01-04 | 2025-12-31 | 2,514 | 2,514 | 0 | 0 | 0 |
| SPY | 2016-01-04 | 2025-12-31 | 2,514 | 2,514 | 0 | 0 | 0 |

Both price bases passed the structural checks across all 7,542 paired rows. The compressed Parquet is 401,610 bytes. Its SHA-256 is `50f3cfd3943dd44a8c90e434db56e535b5a1b27e5704326631943c57aff433c5`. The complete snapshot identity is `c89c9f263ca40094ad2db583c125720018ffdcd7a8f71f2dfc4f5321ae870eed`. The manifest records individual input and audit hashes. The nine canonical source payloads referenced by this snapshot total 1,686,126 bytes.

The action endpoint supplied 40 AAPL dividends and one forward split, 40 MSFT dividends and one merger in which Microsoft was the acquirer, and 38 SPY dividends in the requested event-date interval. All observed adjustment-factor changes above the threshold matched provider action dates. The single pre-2025 raw-price jump above the review threshold coincided with Apple's 4-for-1 split. Split and dividend magnitudes were checked against issuer declarations on the designated sample dates.

**Two benchmark distributions need reconciliation.** Independent distribution histories list SPY ex-dividend dates on March 18, 2016 and June 15, 2018. The downloaded action metadata omits both dates, and the adjusted/raw factor showed no change above five basis points on either date. The audit records both reference checks. Keep the source bars intact and flag analyses that depend on SPY returns spanning those dates until there is an audited correction or explicit exclusion policy. [SPY distribution history](https://chartexchange.com/symbol/nyse-spy/historical/dividends/) · [Independent date cross-check](https://www.slickcharts.com/symbol/SPY/dividend)

## Query the stored data

From the project environment, the following example reads the current snapshot and returns its actual counts, date bounds and quality checks. `history` binds the path, ticker and dates as parameters. The [sample guide](sample-audit.md) includes the underlying SQL examples.

```python
from datetime import date
from pathlib import Path
from marketdata.queries import history, summary

snapshots = Path("data/snapshots")
bars = snapshots / (snapshots / "latest.txt").read_text().strip() / "bars.parquet"
print(summary(bars))
sample = history(bars, "AAPL", date(2020, 8, 27), date(2020, 9, 1))
```

Local raw data, prices and data-bearing artifacts remain private. Provider terms and applicable exchange entitlements govern public redistribution and third-party applications. [Source and licensing review](data-sources.md)

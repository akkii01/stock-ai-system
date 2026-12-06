# Northgate AI Stock Predictor — Data-Quality Audit Report

**Canonical Exchange Calendar:** S&P 500 (`^GSPC`) | **Date Range:** `2015-01-02` to `2026-12-04` (`2,999` trading sessions, `11.92` years)

## 1. Pipeline Summary (Ordered Stages 1–5)
- **Total Market Rows In / Out:** `35,991` in -> `35,988` out (`29,990` equity panel rows across `10` tickers)
- **Duplicate Rows Removed:** `0`
- **Missing Price Gaps Forward-Filled (limit=3, zero backfill):** `0` (long gaps > 3 sessions: `0`)
- **OHLC Invariant Violations Quarantined & Audited:** `0`
- **Return Outliers Flagged (Retained as Earnings/Macro Signal):** `38` rolling 63-day `|z| > 5` flags; `1,839` `1.5x IQR` flags
- **FRED Macro Alignment:** `3,219` raw dates forward-filled onto `2,999` trading days (`0` missing)
- **Post-Clean Missing Price Values:** `0` (`0.00%` — meets PRD Section 3.4 quality bar)

## 2. Per-Symbol Cleaning Ledger
| Ticker | Type | Rows In | Rows Out | Dups | Gaps Filled | Long Gaps (>3d) | OHLC Quarantined | `|z|>5` Flags | `1.5xIQR` Flags |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AAPL` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 0 | 167 |
| `MSFT` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 3 | 158 |
| `JPM` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 4 | 155 |
| `XOM` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 1 | 163 |
| `JNJ` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 4 | 135 |
| `PG` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 2 | 150 |
| `NVDA` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 8 | 153 |
| `KO` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 3 | 140 |
| `CAT` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 3 | 158 |
| `HD` | equity | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 1 | 116 |
| `^GSPC` | benchmark | 2,999 | 2,999 | 0 | 0 | 0 | 0 | 4 | 194 |
| `^VIX` | volatility_index | 3,002 | 2,999 | 0 | 0 | 0 | 0 | 5 | 150 |

## 3. Verification Assertions Passed
- All return and target calculations use **Adjusted Close** (`Adj Close`), preventing split/dividend discontinuities.
- Strictly **no back-filling** applied to any price or macroeconomic series (zero look-ahead bias).
- OHLC invariants (`Low <= min(Open, Close, High)` and `High >= max(Open, Close, Low)`) asserted on 100% of post-clean rows.
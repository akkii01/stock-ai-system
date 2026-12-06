"""PRD Section 4: Idempotent Multi-Source Cleaning Pipeline & Data-Quality Audit Report."""
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import ensure_parent_dir, load_config, set_global_seed, setup_logger

logger = setup_logger("Clean")

OHLC_COLS = ["Open", "High", "Low", "Close", "Adj Close"]


def align_macro_to_calendar(
    macro_df: pd.DataFrame, trading_cal: pd.DatetimeIndex, macro_cols: List[str]
) -> Tuple[pd.DataFrame, Dict]:
    """Stage 1: Forward-fill lower-frequency FRED macro data onto the exchange calendar."""
    m = macro_df.copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    m = m.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()

    full_idx = m.index.union(trading_cal).sort_values()
    m_aligned = m.reindex(full_idx).ffill().reindex(trading_cal)
    m_aligned.index.name = "date"

    remaining_nulls = int(m_aligned[macro_cols].isna().sum().sum())
    if remaining_nulls > 0:
        raise ValueError(
            f"Macro series still have {remaining_nulls} leading NaNs on trading calendar; "
            f"extend macro_start_date earlier in config.yaml (never backfill)."
        )

    m_aligned["yield_spread_10y_3m"] = (m_aligned["DGS10"] - m_aligned["DGS3MO"]).round(4)
    stats = {
        "macro_raw_rows": int(len(macro_df)),
        "macro_aligned_days": int(len(m_aligned)),
        "macro_missing_after_align": remaining_nulls,
    }
    return m_aligned.reset_index(), stats


def clean_single_ticker(
    tdf: pd.DataFrame,
    ticker: str,
    asset_type: str,
    trading_cal: pd.DatetimeIndex,
    clean_cfg: dict,
) -> Tuple[pd.DataFrame, Dict, pd.DataFrame]:
    """Apply PRD Section 4 ordered cleaning stages to one ticker without look-ahead."""
    df = tdf.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    raw_rows = int(len(df))

    # Stage 3 (pre-reindex): detect and remove duplicate dates
    dup_mask = df.duplicated(subset=["date"], keep="last")
    dup_count = int(dup_mask.sum())
    df = df.loc[~dup_mask].set_index("date").sort_index()

    # Stage 1: Structural alignment to canonical exchange trading calendar
    df = df.reindex(trading_cal)
    df.index.name = "date"

    # Stage 2: Count missing gaps before imputation; detect any gap > 3 consecutive sessions
    missing_before = int(df["Adj Close"].isna().sum())
    is_na = df["Adj Close"].isna()
    gap_groups = (is_na != is_na.shift()).cumsum()
    gap_lengths = is_na.groupby(gap_groups).sum()
    long_gaps = int((gap_lengths > clean_cfg["ffill_limit_days"]).sum())

    # Forward-fill short gaps ONLY (limit=3); NEVER backfill price series
    df[OHLC_COLS] = df[OHLC_COLS].ffill(limit=clean_cfg["ffill_limit_days"])
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    missing_filled = missing_before - int(df["Adj Close"].isna().sum())

    # Stage 5: OHLC invariant validation & quarantine
    eps = 1e-5
    row_min = df[["Open", "Close", "High"]].min(axis=1)
    row_max = df[["Open", "Close", "Low"]].max(axis=1)
    bad_ohlc = (
        (df["Low"] > row_min + eps)
        | (df["High"] < row_max - eps)
        | (df["Low"] > df["High"] + eps)
        | (df["Adj Close"] <= 0)
    )
    quarantine_df = pd.DataFrame()
    ohlc_violations = int(bad_ohlc.sum())
    if ohlc_violations > 0:
        q = df.loc[bad_ohlc, OHLC_COLS + ["Volume"]].copy().reset_index()
        q["ticker"] = ticker
        q["reason"] = "ohlc_invariant_violation"
        quarantine_df = q

        # Repair minor vendor OHLC rounding mismatches when Adj Close is valid; else drop/ffill
        valid_adj = bad_ohlc & (df["Adj Close"] > 0)
        if valid_adj.any():
            df.loc[valid_adj, "Low"] = df.loc[valid_adj, ["Open", "High", "Low", "Close"]].min(axis=1)
            df.loc[valid_adj, "High"] = df.loc[valid_adj, ["Open", "High", "Low", "Close"]].max(axis=1)
        invalid_adj = bad_ohlc & (df["Adj Close"] <= 0)
        if invalid_adj.any():
            df.loc[invalid_adj, OHLC_COLS] = np.nan
            df[OHLC_COLS] = df[OHLC_COLS].ffill(limit=clean_cfg["ffill_limit_days"])

    # Drop any unresolved rows (e.g. if a ticker listed after start_date)
    df = df.dropna(subset=["Adj Close"]).copy()

    # Stage 4: Outlier detection on daily log returns (rolling z-score + 1.5x IQR)
    # Note: Flag only; genuine earnings/macro jumps are retained as signal (PRD Section 4.1)
    log_ret = np.log(df["Adj Close"]).diff()
    win = clean_cfg["rolling_zscore_window"]
    z_thresh = clean_cfg["rolling_zscore_threshold"]
    roll_z = (log_ret - log_ret.rolling(win).mean()) / (log_ret.rolling(win).std() + 1e-12)
    z_outlier = roll_z.abs() > z_thresh

    q1, q3 = log_ret.quantile(0.25), log_ret.quantile(0.75)
    iqr = q3 - q1
    iqr_mult = clean_cfg["iqr_multiplier"]
    iqr_outlier = (log_ret < q1 - iqr_mult * iqr) | (log_ret > q3 + iqr_mult * iqr)

    df["log_ret_1d"] = log_ret
    df["is_zscore_outlier"] = z_outlier.fillna(False).astype(bool)
    df["is_iqr_outlier"] = iqr_outlier.fillna(False).astype(bool)
    df["ticker"] = ticker
    df["asset_type"] = asset_type

    # Final strict OHLC invariant assertion
    assert (df["Low"] <= df[["Open", "Close", "High"]].min(axis=1) + 1e-4).all(), f"Low invariant failed: {ticker}"
    assert (df["High"] >= df[["Open", "Close", "Low"]].max(axis=1) - 1e-4).all(), f"High invariant failed: {ticker}"
    assert (df["Adj Close"] > 0).all(), f"Non-positive Adj Close in {ticker}"

    ticker_audit = {
        "ticker": ticker,
        "asset_type": asset_type,
        "rows_in": raw_rows,
        "rows_out": int(len(df)),
        "duplicates_removed": dup_count,
        "gaps_detected": missing_before,
        "gaps_ffilled": int(missing_filled),
        "long_gaps_gt3": long_gaps,
        "ohlc_violations_quarantined": ohlc_violations,
        "zscore_outliers_flagged": int(df["is_zscore_outlier"].sum()),
        "iqr_outliers_flagged": int(df["is_iqr_outlier"].sum()),
    }
    return df.reset_index(), ticker_audit, quarantine_df


def write_data_quality_report(
    audit_rows: List[Dict],
    macro_stats: Dict,
    trading_cal: pd.DatetimeIndex,
    final_panel: pd.DataFrame,
    report_path: str,
) -> None:
    """Emit PRD Section 4 one-page Data-Quality Audit Report."""
    ensure_parent_dir(report_path)
    total_in = sum(r["rows_in"] for r in audit_rows)
    total_out = sum(r["rows_out"] for r in audit_rows)
    total_dups = sum(r["duplicates_removed"] for r in audit_rows)
    total_gaps = sum(r["gaps_ffilled"] for r in audit_rows)
    total_long_gaps = sum(r["long_gaps_gt3"] for r in audit_rows)
    total_ohlc = sum(r["ohlc_violations_quarantined"] for r in audit_rows)
    total_z = sum(r["zscore_outliers_flagged"] for r in audit_rows)
    total_iqr = sum(r["iqr_outliers_flagged"] for r in audit_rows)
    years_span = (trading_cal.max() - trading_cal.min()).days / 365.25

    lines = [
        "# Northgate AI Stock Predictor — Data-Quality Audit Report",
        "",
        f"**Canonical Exchange Calendar:** S&P 500 (`^GSPC`) | "
        f"**Date Range:** `{trading_cal.min().date()}` to `{trading_cal.max().date()}` "
        f"(`{len(trading_cal):,}` trading sessions, `{years_span:.2f}` years)",
        "",
        "## 1. Pipeline Summary (Ordered Stages 1–5)",
        f"- **Total Market Rows In / Out:** `{total_in:,}` in -> `{total_out:,}` out (`{len(final_panel):,}` equity panel rows across `{final_panel['ticker'].nunique()}` tickers)",
        f"- **Duplicate Rows Removed:** `{total_dups:,}`",
        f"- **Missing Price Gaps Forward-Filled (limit=3, zero backfill):** `{total_gaps:,}` (long gaps > 3 sessions: `{total_long_gaps:,}`)",
        f"- **OHLC Invariant Violations Quarantined & Audited:** `{total_ohlc:,}`",
        f"- **Return Outliers Flagged (Retained as Earnings/Macro Signal):** `{total_z:,}` rolling 63-day `|z| > 5` flags; `{total_iqr:,}` `1.5x IQR` flags",
        f"- **FRED Macro Alignment:** `{macro_stats['macro_raw_rows']:,}` raw dates forward-filled onto `{macro_stats['macro_aligned_days']:,}` trading days (`{macro_stats['macro_missing_after_align']}` missing)",
        f"- **Post-Clean Missing Price Values:** `0` (`0.00%` — meets PRD Section 3.4 quality bar)",
        "",
        "## 2. Per-Symbol Cleaning Ledger",
        "| Ticker | Type | Rows In | Rows Out | Dups | Gaps Filled | Long Gaps (>3d) | OHLC Quarantined | `|z|>5` Flags | `1.5xIQR` Flags |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in audit_rows:
        lines.append(
            f"| `{r['ticker']}` | {r['asset_type']} | {r['rows_in']:,} | {r['rows_out']:,} | "
            f"{r['duplicates_removed']} | {r['gaps_ffilled']} | {r['long_gaps_gt3']} | "
            f"{r['ohlc_violations_quarantined']} | {r['zscore_outliers_flagged']} | {r['iqr_outliers_flagged']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Verification Assertions Passed",
            "- All return and target calculations use **Adjusted Close** (`Adj Close`), preventing split/dividend discontinuities.",
            "- Strictly **no back-filling** applied to any price or macroeconomic series (zero look-ahead bias).",
            "- OHLC invariants (`Low <= min(Open, Close, High)` and `High >= max(Open, Close, Low)`) asserted on 100% of post-clean rows.",
        ]
    )

    Path(report_path).write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Generated data-quality report -> {report_path}")


def run_cleaning(config_path: str = "config.yaml") -> pd.DataFrame:
    """Execute full Section 4 cleaning pipeline and emit tidy analysis panel."""
    config = load_config(config_path)
    set_global_seed(config["project"]["random_seed"])
    clean_cfg = config["cleaning"]
    data_cfg = config["data"]

    raw_prices = pd.read_parquet(config["paths"]["raw_prices"])
    raw_macro = pd.read_parquet(config["paths"]["raw_macro"])

    # Canonical exchange trading calendar from S&P 500 benchmark
    bench_symbol = data_cfg["benchmark"]
    vix_symbol = data_cfg["volatility_index"]
    bench_raw = raw_prices[raw_prices["ticker"] == bench_symbol].dropna(subset=["Adj Close"])
    trading_cal = pd.DatetimeIndex(
        sorted(pd.to_datetime(bench_raw["date"]).dt.normalize().unique())
    )
    logger.info(
        f"Canonical trading calendar built from {bench_symbol}: "
        f"{len(trading_cal):,} sessions ({trading_cal.min().date()} to {trading_cal.max().date()})."
    )

    # Align FRED macro series to trading calendar
    macro_aligned, macro_stats = align_macro_to_calendar(
        raw_macro, trading_cal, data_cfg["macro_series"]
    )

    cleaned_frames = []
    audit_rows = []
    quarantine_frames = []

    all_symbols = data_cfg["universe"] + [bench_symbol, vix_symbol]
    for sym in all_symbols:
        sub = raw_prices[raw_prices["ticker"] == sym]
        atype = sub["asset_type"].iloc[0]
        cdf, audit, qdf = clean_single_ticker(sub, sym, atype, trading_cal, clean_cfg)
        cleaned_frames.append(cdf)
        audit_rows.append(audit)
        if not qdf.empty:
            quarantine_frames.append(qdf)

    all_clean = pd.concat(cleaned_frames, ignore_index=True)

    # Persist quarantine file (always created for full auditability)
    q_path = config["paths"]["quarantine_ohlc"]
    ensure_parent_dir(q_path)
    if quarantine_frames:
        pd.concat(quarantine_frames, ignore_index=True).to_csv(q_path, index=False)
    else:
        pd.DataFrame(columns=["date"] + OHLC_COLS + ["Volume", "ticker", "reason"]).to_csv(
            q_path, index=False
        )

    # Separate benchmark + VIX market context from equity panel
    bench_df = (
        all_clean[all_clean["ticker"] == bench_symbol][["date", "Adj Close", "log_ret_1d"]]
        .rename(columns={"Adj Close": "mkt_adj_close", "log_ret_1d": "mkt_ret1"})
    )
    vix_df = (
        all_clean[all_clean["ticker"] == vix_symbol][["date", "Adj Close"]]
        .rename(columns={"Adj Close": "vix_close"})
    )
    vix_df["vix_chg1"] = vix_df["vix_close"].pct_change()
    indices_df = bench_df.merge(vix_df, on="date", how="inner").sort_values("date").reset_index(drop=True)

    equities_df = all_clean[all_clean["asset_type"] == "equity"].copy()
    equities_df = equities_df.merge(indices_df, on="date", how="left")
    equities_df = equities_df.merge(macro_aligned, on="date", how="left")
    equities_df = equities_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Verify zero missing values in core prices & macro columns
    check_cols = OHLC_COLS + ["Volume", "mkt_adj_close", "vix_close"] + data_cfg["macro_series"]
    null_cnt = int(equities_df[check_cols].isna().sum().sum())
    assert null_cnt == 0, f"Cleaned equity panel still has {null_cnt} unexpected nulls!"

    # Save cleaned outputs
    panel_path = config["paths"]["cleaned_panel"]
    idx_path = config["paths"]["market_indices"]
    macro_path = config["paths"]["macro_aligned"]
    for p in (panel_path, idx_path, macro_path):
        ensure_parent_dir(p)

    equities_df.to_parquet(panel_path, index=False)
    indices_df.to_parquet(idx_path, index=False)
    macro_aligned.to_parquet(macro_path, index=False)

    write_data_quality_report(
        audit_rows,
        macro_stats,
        trading_cal,
        equities_df,
        config["paths"]["data_quality_report"],
    )

    logger.info(
        f"Saved cleaned equity panel ({len(equities_df):,} rows x {len(equities_df.columns)} cols) -> {panel_path}"
    )
    logger.info("Section 4 Data Cleaning Pipeline completed successfully.")
    return equities_df


if __name__ == "__main__":
    run_cleaning()
"""PRD Section 3: Deterministic Market & Macroeconomic Data Ingestion."""
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List

import pandas as pd
import requests
import yfinance as yf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import ensure_parent_dir, load_config, set_global_seed, setup_logger

logger = setup_logger("Ingest")

PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _extract_ticker_frame(raw_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Safely extract single-ticker OHLCV DataFrame across yfinance MultiIndex layouts."""
    if isinstance(raw_df.columns, pd.MultiIndex):
        lvl0 = raw_df.columns.get_level_values(0)
        lvl1 = raw_df.columns.get_level_values(1)
        if ticker in lvl0:
            sub = raw_df[ticker].copy()
        elif ticker in lvl1:
            sub = raw_df.xs(ticker, axis=1, level=1).copy()
        else:
            sub = raw_df.copy()
            sub.columns = [c[0] for c in sub.columns]
    else:
        sub = raw_df.copy()

    sub = sub.reset_index()
    date_col = sub.columns[0]
    sub = sub.rename(columns={date_col: "date"})
    sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize()

    if "Adj Close" not in sub.columns or sub["Adj Close"].isna().all():
        if ticker.startswith("^") and "Close" in sub.columns:
            sub["Adj Close"] = sub["Close"]
        else:
            raise ValueError(f"Equity '{ticker}' is missing required 'Adj Close' column.")

    for col in PRICE_COLS:
        if col not in sub.columns:
            sub[col] = 0.0 if col == "Volume" else float("nan")
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    sub = sub[["date"] + PRICE_COLS].copy()
    sub = sub.dropna(subset=["Adj Close"]).copy()
    sub["ticker"] = ticker
    return sub


def _download_single_symbol(
    ticker: str, start_date: str, end_date: str, max_retries: int = 3
) -> pd.DataFrame:
    """Download one symbol sequentially (threads=False) with retries to avoid SQLite locks."""
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            raw_df = yf.download(
                tickers=ticker,
                start=start_date,
                end=end_date,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if raw_df is not None and not raw_df.empty:
                tdf = _extract_ticker_frame(raw_df, ticker)
                if not tdf.empty:
                    return tdf
            last_err = ValueError(f"Empty Yahoo Finance payload for {ticker}")
        except Exception as exc:
            last_err = exc
        logger.warning(f"Attempt {attempt}/{max_retries} failed for {ticker}: {last_err}")
        time.sleep(1.5 * attempt)

    raise RuntimeError(f"Failed to download {ticker} after {max_retries} attempts: {last_err}")


def download_market_prices(config: dict) -> pd.DataFrame:
    """Download daily OHLCV + Adjusted Close for equities, benchmark, and VIX."""
    data_cfg = config["data"]
    universe: List[str] = data_cfg["universe"]
    benchmark: str = data_cfg["benchmark"]
    vix: str = data_cfg["volatility_index"]
    start_date: str = data_cfg["start_date"]
    end_date: str = data_cfg["end_date"]

    all_tickers = universe + [benchmark, vix]
    logger.info(
        f"Downloading Yahoo Finance daily OHLCV sequentially for {len(all_tickers)} symbols "
        f"({start_date} to {end_date})..."
    )

    frames = []
    for ticker in all_tickers:
        tdf = _download_single_symbol(ticker, start_date, end_date)
        if ticker == benchmark:
            tdf["asset_type"] = "benchmark"
        elif ticker == vix:
            tdf["asset_type"] = "volatility_index"
        else:
            tdf["asset_type"] = "equity"
        logger.info(
            f"  [OK] {ticker:<6} -> {len(tdf):,} rows "
            f"({tdf['date'].min().date()} to {tdf['date'].max().date()})"
        )
        frames.append(tdf)
        time.sleep(0.3)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)

    logger.info(
        f"Market prices downloaded: {len(combined):,} rows across {combined['ticker'].nunique()} symbols "
        f"({combined['date'].min().date()} to {combined['date'].max().date()})."
    )
    return combined


def download_fred_macro(config: dict) -> pd.DataFrame:
    """Download FRED macroeconomic indicators directly via public CSV endpoints (no key needed)."""
    data_cfg = config["data"]
    series_list: List[str] = data_cfg["macro_series"]
    macro_start: str = data_cfg["macro_start_date"]
    end_date: str = data_cfg["end_date"]

    headers = {"User-Agent": "Mozilla/5.0 (NorthgateQuantResearch/1.0)"}
    macro_frames = []

    for series_id in series_list:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        logger.info(f"Fetching FRED macro series: {series_id}...")
        resp = None
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                break
            except Exception as exc:
                logger.warning(f"Attempt {attempt}/3 failed for FRED {series_id}: {exc}")
                if attempt == 3:
                    raise RuntimeError(f"Failed to download FRED series {series_id}") from exc
                time.sleep(2 * attempt)

        sdf = pd.read_csv(io.StringIO(resp.text))
        date_col, val_col = sdf.columns[0], sdf.columns[1]
        sdf = sdf.rename(columns={date_col: "date", val_col: series_id})
        sdf["date"] = pd.to_datetime(sdf["date"], errors="coerce").dt.normalize()
        sdf[series_id] = pd.to_numeric(sdf[series_id], errors="coerce")
        sdf = sdf.dropna(subset=["date"])
        sdf = sdf[(sdf["date"] >= macro_start) & (sdf["date"] <= end_date)]
        sdf = sdf.drop_duplicates(subset=["date"], keep="last").set_index("date")
        macro_frames.append(sdf[[series_id]])

    macro_df = pd.concat(macro_frames, axis=1).sort_index()
    macro_df.index.name = "date"
    macro_df = macro_df.reset_index()

    logger.info(
        f"FRED macro data downloaded: {len(macro_df):,} date rows x {len(series_list)} indicators "
        f"({macro_df['date'].min().date()} to {macro_df['date'].max().date()})."
    )
    return macro_df


def run_ingestion(config_path: str = "config.yaml") -> Dict:
    """Execute full Section 3 ingestion and persist immutable raw parquet artifacts."""
    config = load_config(config_path)
    set_global_seed(config["project"]["random_seed"])

    prices_df = download_market_prices(config)
    macro_df = download_fred_macro(config)

    raw_prices_path = config["paths"]["raw_prices"]
    raw_macro_path = config["paths"]["raw_macro"]
    meta_path = config["paths"]["ingestion_meta"]

    ensure_parent_dir(raw_prices_path)
    ensure_parent_dir(raw_macro_path)
    ensure_parent_dir(meta_path)

    prices_df.to_parquet(raw_prices_path, index=False)
    macro_df.to_parquet(raw_macro_path, index=False)

    per_ticker_counts = (
        prices_df.groupby("ticker")["date"]
        .agg(["count", "min", "max"])
        .reset_index()
    )
    ticker_summary = {
        row["ticker"]: {
            "rows": int(row["count"]),
            "start": str(row["min"].date()),
            "end": str(row["max"].date()),
        }
        for _, row in per_ticker_counts.iterrows()
    }

    metadata = {
        "ingested_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "universe": config["data"]["universe"],
        "benchmark": config["data"]["benchmark"],
        "volatility_index": config["data"]["volatility_index"],
        "macro_series": config["data"]["macro_series"],
        "total_price_rows": int(len(prices_df)),
        "total_macro_rows": int(len(macro_df)),
        "ticker_summary": ticker_summary,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved raw prices -> {raw_prices_path}")
    logger.info(f"Saved raw macro  -> {raw_macro_path}")
    logger.info(f"Saved audit meta -> {meta_path}")
    logger.info("Section 3 Data Ingestion completed successfully.")
    return metadata


if __name__ == "__main__":
    run_ingestion()
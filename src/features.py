"""PRD Section 5: Leakage-Free Feature Engineering, Target Framing & Sequence Windowing."""
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import ensure_parent_dir, load_config, set_global_seed, setup_logger

logger = setup_logger("Features")

# Fixed, stationary / scale-invariant feature list (strictly computable at time <= t)
MODEL_FEATURES: List[str] = [
    # 1. Returns
    "ret1",
    "ret5",
    "ret10",
    "ret21",
    "intraday_ret",
    "overnight_gap",
    # 2. Trend (SMA/EMA ratios & normalized MACD)
    "p_sma10",
    "p_sma20",
    "p_sma50",
    "p_sma200",
    "p_ema10",
    "p_ema20",
    "sma20_sma50_ratio",
    "sma50_sma200_ratio",
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",
    # 3. Momentum
    "rsi14",
    "stoch_k",
    "stoch_d",
    "roc10",
    "roc21",
    # 4. Volatility
    "vol10",
    "vol21",
    "atr14_pct",
    "bb_width",
    "bb_pos",
    # 5. Volume
    "vol_zscore20",
    "obv_flow_10",
    "vol_price_div",
    # 6. Calendar
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_turn_of_month",
    # 7. Macro & Market context
    "vix_close",
    "vix_chg1",
    "vix_ratio_20",
    "DGS10",
    "DGS3MO",
    "yield_spread_10y_3m",
    "cpi_chg_21d",
    "UNRATE",
    "mkt_ret1",
    "mkt_ret5",
    "rel_strength_5d",
    # 8. Autoregressive lagged returns & price ratios
    "ret1_lag1",
    "ret1_lag2",
    "ret1_lag3",
    "ret1_lag5",
    "ret1_lag10",
    "p_ratio_lag1",
    "p_ratio_lag2",
    "p_ratio_lag5",
]


def add_features_single_ticker(tdf: pd.DataFrame, feat_cfg: dict) -> pd.DataFrame:
    """Compute all PRD Section 5 technical, volume, calendar, and macro features (time <= t).

    Strictly NO future shifting (.shift(-k)) anywhere in feature computation.
    """
    df = tdf.sort_values("date").copy()
    p = df["Adj Close"].clip(lower=1e-6)
    o = df["Open"].clip(lower=1e-6)
    h = df["High"].clip(lower=1e-6)
    l = df["Low"].clip(lower=1e-6)
    c = df["Close"].clip(lower=1e-6)
    v = df["Volume"].clip(lower=0.0)

    # 1. Returns (using Adjusted Close for inter-day returns; OHLC for intraday/gap)
    df["ret1"] = np.log(p).diff(1)
    df["ret5"] = np.log(p).diff(5)
    df["ret10"] = np.log(p).diff(10)
    df["ret21"] = np.log(p).diff(21)
    df["intraday_ret"] = np.log(c / o)
    df["overnight_gap"] = np.log(o / c.shift(1))

    # 2. Trend indicators (SMA, EMA, price-to-MA ratios, MACD)
    for w in feat_cfg["ma_windows"]:
        sma = p.rolling(w).mean()
        df[f"sma{w}"] = sma
        df[f"p_sma{w}"] = (p / (sma + 1e-12)) - 1.0

    ema10 = p.ewm(span=10, adjust=False).mean()
    ema20 = p.ewm(span=20, adjust=False).mean()
    ema12 = p.ewm(span=12, adjust=False).mean()
    ema26 = p.ewm(span=26, adjust=False).mean()
    df["ema10"] = ema10
    df["ema20"] = ema20
    df["p_ema10"] = (p / (ema10 + 1e-12)) - 1.0
    df["p_ema20"] = (p / (ema20 + 1e-12)) - 1.0
    df["sma20_sma50_ratio"] = (df["sma20"] / (df["sma50"] + 1e-12)) - 1.0
    df["sma50_sma200_ratio"] = (df["sma50"] / (df["sma200"] + 1e-12)) - 1.0

    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    df["macd_pct"] = macd / (p + 1e-12)
    df["macd_signal_pct"] = macd_sig / (p + 1e-12)
    df["macd_hist_pct"] = (macd - macd_sig) / (p + 1e-12)

    # 3. Momentum: RSI(14), Stochastic %K/%D, ROC
    rsi_w = feat_cfg["rsi_window"]
    delta = p.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(rsi_w).mean()
    avg_loss = loss.rolling(rsi_w).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    df["stoch_k"] = ((c - low14) / (high14 - low14 + 1e-12)) * 100.0
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    df["roc10"] = p.pct_change(10)
    df["roc21"] = p.pct_change(21)

    # 4. Volatility: Rolling std, ATR(14), Bollinger Band Width & Position
    df["vol10"] = df["ret1"].rolling(10).std()
    df["vol21"] = df["ret1"].rolling(feat_cfg["vol_window"]).std()

    prev_c = c.shift(1)
    tr = pd.concat(
        [(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1
    ).max(axis=1)
    atr14 = tr.rolling(feat_cfg["atr_window"]).mean()
    df["atr14_pct"] = atr14 / (c + 1e-12)

    bb_w = feat_cfg["bb_window"]
    bb_mid = p.rolling(bb_w).mean()
    bb_sd = p.rolling(bb_w).std()
    bb_upper = bb_mid + 2.0 * bb_sd
    bb_lower = bb_mid - 2.0 * bb_sd
    df["bb_width"] = (4.0 * bb_sd) / (bb_mid + 1e-12)
    df["bb_pos"] = (p - bb_lower) / (bb_upper - bb_lower + 1e-12)

    # 5. Volume: Volume z-score, normalized OBV flow, volume/price divergence
    v_mean20 = v.rolling(20).mean()
    v_std20 = v.rolling(20).std()
    df["vol_zscore20"] = ((v - v_mean20) / (v_std20 + 1e-12)).clip(-6.0, 6.0)

    signed_vol = np.sign(df["ret1"].fillna(0.0)) * v
    df["obv"] = signed_vol.cumsum()
    df["obv_flow_10"] = signed_vol.rolling(10).sum() / (v.rolling(10).sum() + 1.0)
    df["vol_price_div"] = df["vol_zscore20"] * df["ret1"]

    # 6. Calendar encodings
    dow = df["date"].dt.day_of_week
    month = df["date"].dt.month
    day_num = df["date"].dt.day
    df["dow"] = dow.astype(int)
    df["month"] = month.astype(int)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    df["is_turn_of_month"] = ((day_num <= 3) | (day_num >= 28)).astype(int)

    # 7. Market & Macro derived features
    df["vix_ratio_20"] = (df["vix_close"] / (df["vix_close"].rolling(20).mean() + 1e-12)) - 1.0
    df["cpi_chg_21d"] = df["CPIAUCSL"].pct_change(21)
    df["mkt_ret5"] = np.log(df["mkt_adj_close"].clip(lower=1e-6)).diff(5)
    df["rel_strength_5d"] = df["ret5"] - df["mkt_ret5"]

    # 8. Autoregressive lagged returns & price ratios (strictly past)
    for lag in feat_cfg["target_lags"]:
        df[f"ret1_lag{lag}"] = df["ret1"].shift(lag)
    for lag in (1, 2, 5):
        df[f"p_ratio_lag{lag}"] = (p / (p.shift(lag) + 1e-12)) - 1.0

    return df


def attach_targets_single_ticker(tdf: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Attach forward prediction targets separately from feature generation."""
    df = tdf.sort_values("date").copy()
    p = df["Adj Close"]
    # Forward target: next-day Adjusted Close and next-day log return
    df["target_date"] = df["date"].shift(-horizon)
    df["target_adj_close"] = p.shift(-horizon)
    df["target_log_ret_1d"] = np.log(df["target_adj_close"] / p)
    df["target_direction"] = (df["target_log_ret_1d"] > 0).astype(int)
    return df


def make_sequences(
    X: np.ndarray, y: np.ndarray, L: int = 60, horizon: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """PRD Listing 5.2 sliding-window generator for LSTM/GRU/BiLSTM/Transformer.

    Given split-internal arrays (X, y) where y[t] is the target aligned with feature row t
    (representing the `horizon`-day forward outcome after day t), builds windows of length L:
        X_seq[k] = X[k : k + L]  (features from day k through day k + L - 1)
        y_seq[k] = y[k + L - 1]  (target after day k + L - 1)
    Calling this strictly inside each split guarantees ZERO cross-boundary leakage.
    """
    if len(X) < L:
        raise ValueError(f"Split length ({len(X)}) is shorter than sequence length L={L}.")
    n_samples = len(X) - L + 1
    Xs = np.empty((n_samples, L, X.shape[1]), dtype=np.float32)
    ys = np.empty((n_samples,), dtype=np.float32)
    for i in range(n_samples):
        Xs[i] = X[i : i + L]
        ys[i] = y[i + L - 1]
    return Xs, ys


def build_feature_panel(clean_df: pd.DataFrame, config: dict) -> Tuple[pd.DataFrame, Dict]:
    """Build complete feature panel, attach targets, and assign leak-free chronological splits."""
    feat_cfg = config["features"]
    split_cfg = config["splitting"]
    horizon = feat_cfg["forecast_horizon"]

    logger.info(
        f"Engineering {len(MODEL_FEATURES)} features across {clean_df['ticker'].nunique()} equities..."
    )

    frames = []
    for ticker, grp in clean_df.groupby("ticker", sort=True):
        fdf = add_features_single_ticker(grp, feat_cfg)
        fdf = attach_targets_single_ticker(fdf, horizon=horizon)
        frames.append(fdf)

    panel = pd.concat(frames, ignore_index=True)
    before_drop = len(panel)

    # Drop warm-up rows (first 200 sessions for SMA-200) and final row without forward target
    req_cols = MODEL_FEATURES + ["target_log_ret_1d", "target_adj_close", "target_date"]
    panel = panel.dropna(subset=req_cols).reset_index(drop=True)
    dropped_warmup = before_drop - len(panel)
    logger.info(
        f"Dropped {dropped_warmup:,} warm-up/tail rows. Valid feature rows: {len(panel):,}"
    )

    # Strict chronological 70 / 15 / 15 split on shared unique trading dates
    unique_dates = np.sort(panel["date"].unique())
    n_dates = len(unique_dates)
    train_end_idx = int(n_dates * split_cfg["train_ratio"])
    val_end_idx = int(n_dates * (split_cfg["train_ratio"] + split_cfg["val_ratio"]))

    val_start_date = pd.Timestamp(unique_dates[train_end_idx])
    test_start_date = pd.Timestamp(unique_dates[val_end_idx])

    panel["split"] = np.where(
        panel["date"] < val_start_date,
        "train",
        np.where(panel["date"] < test_start_date, "val", "test"),
    )

    # Extra strict boundary purge: ensure a split's target_date never spills into the next split
    boundary_leak_mask = (
        ((panel["split"] == "train") & (panel["target_date"] >= val_start_date))
        | ((panel["split"] == "val") & (panel["target_date"] >= test_start_date))
    )
    purged_cnt = int(boundary_leak_mask.sum())
    if purged_cnt > 0:
        panel = panel.loc[~boundary_leak_mask].reset_index(drop=True)
        logger.info(f"Purged {purged_cnt} boundary rows so target_date never crosses split edges.")

    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Strict integrity & leakage assertions
    assert int(panel[MODEL_FEATURES].isna().sum().sum()) == 0, "NaNs found in MODEL_FEATURES!"
    assert np.isfinite(panel[MODEL_FEATURES].to_numpy(dtype=np.float64)).all(), "Infs found in features!"

    max_tr_target = panel.loc[panel["split"] == "train", "target_date"].max()
    min_va_date = panel.loc[panel["split"] == "val", "date"].min()
    max_va_target = panel.loc[panel["split"] == "val", "target_date"].max()
    min_te_date = panel.loc[panel["split"] == "test", "date"].min()

    assert max_tr_target < min_va_date, "Target date leakage between train and val!"
    assert max_va_target < min_te_date, "Target date leakage between val and test!"

    # Verify sequence windowing works cleanly inside each split
    seq_len = feat_cfg["sequence_length"]
    sample_ticker = config["data"]["target_ticker_default"]
    sample_test = panel[(panel["ticker"] == sample_ticker) & (panel["split"] == "test")]
    Xs_chk, ys_chk = make_sequences(
        sample_test[MODEL_FEATURES].to_numpy(dtype=np.float32),
        sample_test["target_log_ret_1d"].to_numpy(dtype=np.float32),
        L=seq_len,
        horizon=horizon,
    )
    logger.info(
        f"Verified split-internal sequence windowing on {sample_ticker} test split -> "
        f"X_seq shape: {Xs_chk.shape}, y_seq shape: {ys_chk.shape}"
    )

    split_summary = {}
    for sp in ("train", "val", "test"):
        sub = panel[panel["split"] == sp]
        split_summary[sp] = {
            "total_rows": int(len(sub)),
            "trading_days": int(sub["date"].nunique()),
            "start_date": str(sub["date"].min().date()),
            "end_date": str(sub["date"].max().date()),
            "aligned_eval_days_after_L60": int(sub["date"].nunique() - seq_len + 1),
        }

    metadata = {
        "target_definition": "Next-day Adjusted Close log return: ln(AdjClose_{t+1} / AdjClose_t), inverted back to price space via P_hat_{t+1} = AdjClose_t * exp(r_hat)",
        "num_features": len(MODEL_FEATURES),
        "feature_columns": MODEL_FEATURES,
        "sequence_length": seq_len,
        "forecast_horizon": horizon,
        "total_panel_rows": int(len(panel)),
        "tickers": sorted(panel["ticker"].unique().tolist()),
        "splits": split_summary,
    }
    return panel, metadata


def run_feature_engineering(config_path: str = "config.yaml") -> pd.DataFrame:
    """Execute full PRD Section 5 feature engineering stage."""
    config = load_config(config_path)
    set_global_seed(config["project"]["random_seed"])

    in_path = Path(config["paths"]["cleaned_panel"])
    if not in_path.exists():
        raise FileNotFoundError(f"Cleaned panel missing at {in_path}. Run python src/clean.py first.")

    clean_df = pd.read_parquet(in_path)
    clean_df["date"] = pd.to_datetime(clean_df["date"])

    panel, metadata = build_feature_panel(clean_df, config)

    out_path = config["paths"]["features_panel"]
    meta_path = config["paths"]["feature_meta"]
    ensure_parent_dir(out_path)
    ensure_parent_dir(meta_path)

    panel.to_parquet(out_path, index=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    sp = metadata["splits"]
    logger.info(
        f"Chronological splits -> "
        f"Train: {sp['train']['trading_days']} days ({sp['train']['start_date']} to {sp['train']['end_date']}) | "
        f"Val: {sp['val']['trading_days']} days ({sp['val']['start_date']} to {sp['val']['end_date']}) | "
        f"Test: {sp['test']['trading_days']} days ({sp['test']['start_date']} to {sp['test']['end_date']})"
    )
    logger.info(f"Saved feature panel ({len(panel):,} rows x {len(panel.columns)} cols) -> {out_path}")
    logger.info(f"Saved feature metadata -> {meta_path}")
    logger.info("Section 5 Feature Engineering completed successfully.")
    return panel


if __name__ == "__main__":
    run_feature_engineering()
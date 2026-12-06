"""PRD Section 12: Transparent Rule-Based AI Recommendation Engine & Portfolio Rebalancing."""
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.math_utils import TRADING_DAYS, sharpe_ratio
from src.utils import load_config, set_global_seed, setup_logger

logger = setup_logger("Recommend")

ROOT = Path(__file__).resolve().parent.parent


def recommend_action(score: float, low: float = -0.20, high: float = 0.20) -> str:
    """PRD Listing 12.1: Transparent thresholds with a no-trade band to avoid churning on noise."""
    if score >= high:
        return "BUY"
    if score <= low:
        return "SELL"
    return "HOLD"


def compute_rebalancing_plan(
    current_w: Dict[str, float], target_w: Dict[str, float], band: float = 0.05
) -> pd.DataFrame:
    """PRD Listing 12.1: Compare current vs target Max-Sharpe weights using a 5% drift band."""
    rows = []
    for ticker in sorted(target_w.keys()):
        cw = float(current_w.get(ticker, 0.0))
        tw = float(target_w[ticker])
        drift = tw - cw
        if abs(drift) > band:
            action = "INCREASE" if drift > 0 else "REDUCE"
        else:
            action = "HOLD WEIGHT"
        rows.append(
            {
                "ticker": ticker,
                "current_weight_pct": round(cw * 100.0, 2),
                "target_weight_pct": round(tw * 100.0, 2),
                "drift_pct": round(drift * 100.0, 2),
                "rebalance_action": action,
            }
        )
    return pd.DataFrame(rows)


def _zscore_bounded(series: pd.Series) -> pd.Series:
    """Normalise cross-sectional signal smoothly into [-1, +1] via tanh(z-score)."""
    sd = float(series.std())
    if sd < 1e-12:
        return pd.Series(0.0, index=series.index)
    z = (series - float(series.mean())) / sd
    return pd.Series(np.tanh(z.values * 0.75), index=series.index)


def run_recommendation_engine(config_path: str = "config.yaml") -> Dict:
    """Fuse Forecast + Sentiment + Risk signals -> BUY/HOLD/SELL, Rebalancing & Hit-Rate Backtest."""
    config = load_config(config_path)
    set_global_seed(config["project"]["random_seed"])
    rec_cfg = config["recommendation"]
    w_fc = float(rec_cfg["weight_forecast"])
    w_sent = float(rec_cfg["weight_sentiment"])
    w_risk = float(rec_cfg["weight_risk"])
    buy_th = float(rec_cfg["buy_threshold"])
    sell_th = float(rec_cfg["sell_threshold"])
    band = float(config["portfolio"]["rebalance_band"])
    rf = float(config["portfolio"]["risk_free_rate"])

    models_dir = ROOT / config["paths"]["models_dir"]
    test_preds = pd.read_parquet(models_dir / "test_predictions_all_models.parquet")
    test_preds["date"] = pd.to_datetime(test_preds["date"])
    sent_daily = pd.read_parquet(ROOT / config["paths"]["sentiment_daily"])
    sent_daily["date"] = pd.to_datetime(sent_daily["date"])
    weights_df = pd.read_csv(models_dir / "portfolio_weights.csv")

    with open(models_dir / "forecasting_summary.json", "r", encoding="utf-8") as f:
        fc_summary = json.load(f)
    with open(models_dir / "math_verification.json", "r", encoding="utf-8") as f:
        math_ver = json.load(f)

    best_key = fc_summary["best_model_key"]
    best_name = fc_summary["best_model_name"]
    pred_ret_col = f"ret_pred_{best_key}"
    pred_px_col = f"price_pred_{best_key}"

    # Merge test forecasts with daily sentiment
    panel = test_preds.merge(
        sent_daily[["date", "ticker", "sentiment_score", "sentiment_ma3", "article_count"]],
        on=["date", "ticker"],
        how="left",
    )
    panel["sentiment_score"] = panel["sentiment_score"].fillna(0.0)
    panel["sentiment_ma3"] = panel["sentiment_ma3"].fillna(0.0)

    # Risk profile per asset (Volatility + |Max Drawdown| + Beta)
    asset_risk_raw = {}
    for ticker, stats in math_ver["per_asset_financial_metrics"].items():
        asset_risk_raw[ticker] = (
            stats["ann_volatility_pct"] / 100.0
            + abs(stats["max_drawdown_pct"]) / 100.0
            + max(stats["beta_vs_sp500"] - 1.0, 0.0) * 0.25
        )
    risk_series = pd.Series(asset_risk_raw)
    risk_norm_map = _zscore_bounded(risk_series).to_dict()

    # 1. Latest Snapshot Recommendations (per ticker)
    latest_date = panel["date"].max()
    latest = panel[panel["date"] == latest_date].sort_values("ticker").copy()
    # Smooth recent 5-day forecast signal & 30-day sentiment per ticker for stable recommendation
    recent_fc = (
        panel.sort_values("date")
        .groupby("ticker")[pred_ret_col]
        .apply(lambda s: float(s.tail(5).mean()))
    )
    recent_sent_df = pd.read_csv(models_dir / "sentiment_per_ticker.csv").set_index("ticker")

    latest["raw_forecast_5d_mean_bps"] = latest["ticker"].map(recent_fc) * 10000.0
    latest["raw_sentiment_finbert"] = latest["ticker"].map(recent_sent_df["finbert_mean"]).fillna(0.0)
    latest["raw_ann_vol_pct"] = latest["ticker"].map(
        {t: v["ann_volatility_pct"] for t, v in math_ver["per_asset_financial_metrics"].items()}
    )
    latest["raw_beta"] = latest["ticker"].map(
        {t: v["beta_vs_sp500"] for t, v in math_ver["per_asset_financial_metrics"].items()}
    )

    latest["forecast_signal"] = _zscore_bounded(latest["raw_forecast_5d_mean_bps"]).round(4)
    latest["sentiment_signal"] = np.clip(latest["raw_sentiment_finbert"] * 2.0, -1.0, 1.0).round(4)
    latest["risk_signal"] = latest["ticker"].map(risk_norm_map).round(4)

    latest["composite_score"] = (
        w_fc * latest["forecast_signal"]
        + w_sent * latest["sentiment_signal"]
        - w_risk * latest["risk_signal"]
    ).round(4)
    latest["recommendation"] = latest["composite_score"].apply(
        lambda s: recommend_action(s, low=sell_th, high=buy_th)
    )

    # Human-readable explanation per asset
    def _explain(row) -> str:
        parts = []
        if row["forecast_signal"] > 0.15:
            parts.append("bullish model forecast")
        elif row["forecast_signal"] < -0.15:
            parts.append("bearish model forecast")
        else:
            parts.append("neutral model forecast")

        if row["sentiment_signal"] > 0.12:
            parts.append("positive FinBERT news tone")
        elif row["sentiment_signal"] < -0.12:
            parts.append("negative FinBERT news tone")
        else:
            parts.append("neutral news tone")

        if row["risk_signal"] > 0.25:
            parts.append("elevated volatility/beta discount")
        elif row["risk_signal"] < -0.25:
            parts.append("defensive low-risk profile")
        return "; ".join(parts).capitalize() + "."

    latest["rationale"] = latest.apply(_explain, axis=1)

    rec_cols = [
        "ticker",
        "curr_adj_close",
        pred_px_col,
        "forecast_signal",
        "sentiment_signal",
        "risk_signal",
        "composite_score",
        "recommendation",
        "raw_ann_vol_pct",
        "raw_beta",
        "rationale",
    ]
    rec_table = latest[rec_cols].rename(
        columns={
            "curr_adj_close": "last_adj_close",
            pred_px_col: "predicted_next_close",
        }
    ).sort_values("composite_score", ascending=False).reset_index(drop=True)
    rec_table.to_csv(models_dir / "recommendations_table.csv", index=False)

    # 2. Portfolio Rebalancing Plan (Default Current = Equal-Weight vs Target = Max-Sharpe)
    current_w = {row["ticker"]: float(row["equal_weight"]) for _, row in weights_df.iterrows()}
    target_w = {row["ticker"]: float(row["max_sharpe_weight"]) for _, row in weights_df.iterrows()}
    rebal_df = compute_rebalancing_plan(current_w, target_w, band=band)
    rebal_df.to_csv(models_dir / "rebalancing_plan.csv", index=False)

    # 3. Backtested Hit-Rate vs Buy-and-Hold over Out-of-Sample Test Window (PRD Section 14.1)
    panel["risk_sig"] = panel["ticker"].map(risk_norm_map)
    panel["fc_sig_cs"] = panel.groupby("date")[pred_ret_col].transform(_zscore_bounded)
    panel["sent_sig_cs"] = np.clip(panel["sentiment_ma3"] * 2.0, -1.0, 1.0)
    panel["comp_daily"] = w_fc * panel["fc_sig_cs"] + w_sent * panel["sent_sig_cs"] - w_risk * panel["risk_sig"]
    panel["action_daily"] = panel["comp_daily"].apply(lambda s: recommend_action(s, low=sell_th, high=buy_th))
    panel["actual_simple_ret"] = np.exp(panel["target_log_ret_1d"]) - 1.0

    buy_rows = panel[panel["action_daily"] == "BUY"]
    sell_rows = panel[panel["action_daily"] == "SELL"]
    buy_hit = float((buy_rows["actual_simple_ret"] > 0).mean() * 100.0) if len(buy_rows) > 0 else 0.0
    sell_hit = float((sell_rows["actual_simple_ret"] < 0).mean() * 100.0) if len(sell_rows) > 0 else 0.0
    bh_pos_rate = float((panel["actual_simple_ret"] > 0).mean() * 100.0)

    # Signal-weighted long-only strategy (overweight BUY, neutral HOLD, avoid SELL) vs Equal-Weight Buy-and-Hold
    panel["pos_weight"] = panel["action_daily"].map({"BUY": 1.5, "HOLD": 1.0, "SELL": 0.25})
    daily_strat = (
        panel.groupby("date")
        .apply(lambda g: float(np.sum(g["pos_weight"] * g["actual_simple_ret"]) / np.sum(g["pos_weight"])), include_groups=False)
    )
    daily_bh = panel.groupby("date")["actual_simple_ret"].mean()

    strat_cum = float(np.prod(1.0 + daily_strat.values) - 1.0) * 100.0
    bh_cum = float(np.prod(1.0 + daily_bh.values) - 1.0) * 100.0
    strat_sharpe = sharpe_ratio(daily_strat.values, risk_free_rate=rf)
    bh_sharpe = sharpe_ratio(daily_bh.values, risk_free_rate=rf)

    summary = {
        "as_of_date": str(latest_date.date()),
        "forecast_model_used": best_name,
        "signal_weights": {"forecast": w_fc, "sentiment": w_sent, "risk_discount": w_risk},
        "decision_thresholds": {"buy_gte": buy_th, "sell_lte": sell_th, "rebalance_band": band},
        "current_action_counts": rec_table["recommendation"].value_counts().to_dict(),
        "backtest_hit_rate_oos": {
            "buy_calls": int(len(buy_rows)),
            "buy_hit_rate_pct": round(buy_hit, 2),
            "sell_calls": int(len(sell_rows)),
            "sell_hit_rate_pct": round(sell_hit, 2),
            "buy_and_hold_positive_day_rate_pct": round(bh_pos_rate, 2),
            "signal_tilted_cum_return_pct": round(strat_cum, 2),
            "buy_and_hold_cum_return_pct": round(bh_cum, 2),
            "signal_tilted_sharpe": round(strat_sharpe, 4),
            "buy_and_hold_sharpe": round(bh_sharpe, 4),
        },
        "disclaimer": "Educational research and decision-support output only. Not financial advice.",
    }
    with open(models_dir / "recommendations_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 96)
    print(f"  NORTHGATE SECTION 12 — AI RECOMMENDATIONS & REBALANCING (AS OF {latest_date.date()})")
    print("=" * 96)
    print(
        rec_table[
            ["ticker", "last_adj_close", "predicted_next_close", "forecast_signal", "sentiment_signal", "risk_signal", "composite_score", "recommendation"]
        ].to_string(index=False)
    )
    print("-" * 96)
    print("Portfolio Rebalancing Plan (Equal-Weight -> Max-Sharpe, 5% Drift Band):")
    print(rebal_df.to_string(index=False))
    print("-" * 96)
    bt = summary["backtest_hit_rate_oos"]
    print(
        f"OOS Hit-Rate Backtest -> BUY Hit-Rate: {bt['buy_hit_rate_pct']:.2f}% ({bt['buy_calls']} calls) | "
        f"Buy&Hold Positive Days: {bt['buy_and_hold_positive_day_rate_pct']:.2f}% | "
        f"Signal Strategy Sharpe: {bt['signal_tilted_sharpe']:.3f} vs B&H: {bt['buy_and_hold_sharpe']:.3f}"
    )
    print("=" * 96 + "\n")
    logger.info("Section 12 Recommendation & Rebalancing Engine completed successfully.")
    return summary


if __name__ == "__main__":
    run_recommendation_engine()
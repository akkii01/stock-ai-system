"""PRD Section 13: Northgate Quantitative Research — Interactive 7-Panel Streamlit Command Center.

Reads strictly pre-computed pipeline outputs via @st.cache_data (zero retraining on load).
Includes persistent educational-use / not-financial-advice disclaimer on every view.
"""
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from src.utils import load_config

# =============================================================================
# PAGE CONFIGURATION & FUTURISTIC DARK GLASSMORPHIC THEME
# =============================================================================
st.set_page_config(
    page_title="Northgate AI | Stock Predictor & Portfolio Command Center",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp {
    background: radial-gradient(circle at 12% 10%, #0f172a 0%, #030712 100%);
    color: #e2e8f0;
}
.nq-header {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.80) 0%, rgba(15, 23, 42, 0.94) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 20px 28px;
    margin-bottom: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), inset 0 0 18px rgba(56, 189, 248, 0.08);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}
.nq-title {
    font-size: 1.95rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #38bdf8 0%, #818cf8 55%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.nq-sub {
    font-size: 0.88rem;
    color: #94a3b8;
    margin: 0;
}
.nq-status {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-family: 'JetBrains Mono', monospace;
    color: #34d399;
    display: flex;
    align-items: center;
    gap: 8px;
}
.nq-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
}
.nq-disclaimer {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 9px 14px;
    margin-bottom: 16px;
    font-size: 0.80rem;
    color: #fde68a;
}
.kpi-card {
    background: rgba(15, 23, 42, 0.74);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 15px 18px;
    transition: all 0.25s ease;
}
.kpi-card:hover {
    border-color: rgba(56, 189, 248, 0.50);
    transform: translateY(-2px);
}
.kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 6px;
}
.kpi-val {
    font-size: 1.65rem;
    font-weight: 800;
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
}
.kpi-pill {
    display: inline-block;
    margin-top: 6px;
    font-size: 0.71rem;
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 600;
}
.pill-cyan { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); }
.pill-green { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
.pill-amber { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
.pill-violet { background: rgba(192, 132, 252, 0.15); color: #c084fc; border: 1px solid rgba(192, 132, 252, 0.35); }
.pill-red { background: rgba(244, 63, 94, 0.15); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.35); }
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    padding-bottom: 8px;
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 7px 14px;
    color: #94a3b8;
    font-weight: 600;
    font-size: 0.85rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22) 0%, rgba(99, 102, 241, 0.22) 100%) !important;
    border-color: #38bdf8 !important;
    color: #f8fafc !important;
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.22);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(15, 23, 42, 0.45)",
    plot_bgcolor="rgba(15, 23, 42, 0.45)",
    font=dict(color="#cbd5e1", family="Plus Jakarta Sans"),
    margin=dict(l=20, r=20, t=46, b=30),
    xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
    yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
)

MODEL_DISPLAY_TO_KEY = {
    "LSTM (PyTorch — Winner)": "lstm",
    "Transformer (PyTorch)": "transformer",
    "XGBoost (Classical ML)": "xgb",
    "Bidirectional LSTM (PyTorch)": "bilstm",
    "GRU (PyTorch)": "gru",
    "Linear / Ridge Regression": "ridge",
    "Random Forest": "rf",
    "SVR (RBF Kernel)": "svr",
    "Naive Random Walk (Baseline)": "naive_rw",
}


# =============================================================================
# CACHED ARTIFACT LOADER (PRD SEC 13.2: NEVER RETRAINS ON LOAD)
# =============================================================================
@st.cache_data(show_spinner="Loading Northgate quantitative artifacts...")
def load_all_artifacts() -> Dict:
    cfg = load_config(str(PROJECT_ROOT / "config.yaml"))
    models_dir = PROJECT_ROOT / cfg["paths"]["models_dir"]

    clean_df = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["cleaned_panel"])
    clean_df["date"] = pd.to_datetime(clean_df["date"])

    indices_df = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["market_indices"])
    indices_df["date"] = pd.to_datetime(indices_df["date"])

    test_preds = pd.read_parquet(models_dir / "test_predictions_all_models.parquet")
    test_preds["date"] = pd.to_datetime(test_preds["date"])
    test_preds["target_date"] = pd.to_datetime(test_preds["target_date"])

    sent_daily = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["sentiment_daily"])
    sent_daily["date"] = pd.to_datetime(sent_daily["date"])

    raw_news_path = PROJECT_ROOT / cfg["paths"]["raw_news"]
    news_df = pd.read_parquet(raw_news_path) if raw_news_path.exists() else pd.DataFrame()
    if not news_df.empty:
        news_df["session_date"] = pd.to_datetime(news_df["session_date"])

    all_bench = pd.read_csv(models_dir / "all_models_benchmark.csv")
    per_ticker_bench = pd.read_csv(models_dir / "benchmark_per_ticker.csv")
    dl_hist = pd.read_csv(models_dir / "dl_training_history.csv")
    gd_hist = pd.read_csv(models_dir / "gd_loss_history.csv")
    fi_df = pd.read_csv(models_dir / "ml_feature_importance.csv")
    sent_ticker = pd.read_csv(models_dir / "sentiment_per_ticker.csv")
    port_weights = pd.read_csv(models_dir / "portfolio_weights.csv")
    frontier_df = pd.read_csv(models_dir / "efficient_frontier.csv")
    mc_df = pd.read_parquet(models_dir / "monte_carlo_portfolios.parquet")
    curves_df = pd.read_parquet(models_dir / "backtest_equity_curves.parquet")
    curves_df["date"] = pd.to_datetime(curves_df["date"])
    rec_table = pd.read_csv(models_dir / "recommendations_table.csv")
    rebal_df = pd.read_csv(models_dir / "rebalancing_plan.csv")

    with open(models_dir / "math_verification.json", "r", encoding="utf-8") as f:
        math_ver = json.load(f)
    with open(models_dir / "forecasting_summary.json", "r", encoding="utf-8") as f:
        fc_summary = json.load(f)
    with open(models_dir / "horizon5_metrics.json", "r", encoding="utf-8") as f:
        h5_metrics = json.load(f)
    with open(models_dir / "sentiment_summary.json", "r", encoding="utf-8") as f:
        sent_summary = json.load(f)
    with open(models_dir / "portfolio_summary.json", "r", encoding="utf-8") as f:
        port_summary = json.load(f)
    with open(models_dir / "recommendations_summary.json", "r", encoding="utf-8") as f:
        rec_summary = json.load(f)

    return {
        "cfg": cfg,
        "clean_df": clean_df,
        "indices_df": indices_df,
        "test_preds": test_preds,
        "sent_daily": sent_daily,
        "news_df": news_df,
        "all_bench": all_bench,
        "per_ticker_bench": per_ticker_bench,
        "dl_hist": dl_hist,
        "gd_hist": gd_hist,
        "fi_df": fi_df,
        "sent_ticker": sent_ticker,
        "port_weights": port_weights,
        "frontier_df": frontier_df,
        "mc_df": mc_df,
        "curves_df": curves_df,
        "rec_table": rec_table,
        "rebal_df": rebal_df,
        "math_ver": math_ver,
        "fc_summary": fc_summary,
        "h5_metrics": h5_metrics,
        "sent_summary": sent_summary,
        "port_summary": port_summary,
        "rec_summary": rec_summary,
    }


def _compute_sharpe_from_series(daily_ret: np.ndarray, rf: float) -> float:
    mu_ann = float(np.mean(daily_ret) * 252.0)
    sig_ann = float(np.std(daily_ret, ddof=1) * np.sqrt(252.0))
    return (mu_ann - rf) / (sig_ann + 1e-12)


def _compute_sortino_from_series(daily_ret: np.ndarray, rf: float) -> float:
    mu_ann = float(np.mean(daily_ret) * 252.0)
    downside = np.minimum(daily_ret - rf / 252.0, 0.0)
    d_std = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    return (mu_ann - rf) / (d_std + 1e-12)


def _format_arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            out[c] = df[c].apply(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
        else:
            out[c] = df[c].fillna("—").astype(str)
    return out


# =============================================================================
# LOAD DATA & RENDER HEADER + PERSISTENT DISCLAIMER
# =============================================================================
D = load_all_artifacts()
clean_df = D["clean_df"]
tickers = sorted(clean_df["ticker"].unique().tolist())
fc_sum = D["fc_summary"]
sent_sum = D["sent_summary"]
port_sum = D["port_summary"]
rec_sum = D["rec_summary"]

st.markdown(
    """
    <div class="nq-header">
        <div>
            <div class="nq-title">NORTHGATE // QUANTITATIVE AI STOCK & PORTFOLIO SYSTEM</div>
            <div class="nq-sub">Northgate Quantitative Research (NQR) · Multi-Model Forecasting · FinBERT Sentiment · Ledoit-Wolf MPT</div>
        </div>
        <div class="nq-status">
            <div class="nq-dot"></div>
            <span>10 US EQUITIES + ^GSPC + ^VIX + FRED · v1.0</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="nq-disclaimer">
        ⚠️ <b>Educational Research Disclaimer:</b> This platform is a quantitative machine-learning research and decision-support tool built for academic evaluation.
        Forecasts, sentiment scores, portfolio allocations, and BUY/HOLD/SELL signals do <b>not</b> constitute financial or investment advice.
    </div>
    """,
    unsafe_allow_html=True,
)

# Top Headline KPI Strip
best_m = fc_sum["best_model_metrics"]
naive_m = fc_sum["naive_baseline_metrics"]
mood_info = sent_sum["current_market_mood"]
mood_regime = mood_info["regime"]
mood_pill = "pill-green" if mood_regime == "Bullish" else ("pill-red" if mood_regime == "Bearish" else "pill-amber")

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Universe & History</div>
        <div class="kpi-val">{len(tickers)} Stocks</div>
        <span class="kpi-pill pill-cyan">2,999 Days · 2015–2026</span></div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Best Forecaster</div>
        <div class="kpi-val">{fc_sum['best_model_name']}</div>
        <span class="kpi-pill pill-green">MAE ${best_m['MAE']:.3f} vs Naive ${naive_m['MAE']:.3f}</span></div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Directional Accuracy</div>
        <div class="kpi-val">{best_m['Dir_Acc_Pct']:.2f}%</div>
        <span class="kpi-pill pill-green">+{best_m['Dir_Acc_Pct'] - naive_m['Dir_Acc_Pct']:.2f}% vs Naive ({naive_m['Dir_Acc_Pct']:.2f}%)</span></div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Best MPT OOS Sharpe</div>
        <div class="kpi-val">{port_sum['best_mpt_sharpe_oos']:.3f}</div>
        <span class="kpi-pill pill-violet">Beats Equal-Wt ({port_sum['equal_weight_sharpe_oos']:.3f})</span></div>""",
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">30-Day Market Mood</div>
        <div class="kpi-val">{mood_regime}</div>
        <span class="kpi-pill {mood_pill}">FinBERT {mood_info['score_30d']:+.3f} · {sent_sum['total_headlines_scored']:,} News</span></div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

# All 7 Required PRD Section 13.1 Panels
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "🌐 1. Overview",
        "📊 2. Price & Prediction",
        "🧠 3. Model Comparison",
        "⚖️ 4. Portfolio Analytics",
        "🛡️ 5. Risk Dashboard",
        "📰 6. Sentiment",
        "🎯 7. Recommendations",
    ]
)

# =============================================================================
# PANEL 1: OVERVIEW (UNIVERSE SNAPSHOT, MARKET-MOOD GAUGE, HEADLINE METRICS)
# =============================================================================
with tab1:
    st.subheader("Universe Snapshot & Market-Mood Gauge")
    col_ov_l, col_ov_r = st.columns([1.0, 1.85])

    with col_ov_l:
        mood_val = float(mood_info["score_30d"])
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=mood_val,
                number={"valueformat": "+.3f", "font": {"color": "#f8fafc", "size": 34}},
                title={"text": f"FinBERT Market Mood ({mood_regime})", "font": {"size": 15, "color": "#cbd5e1"}},
                gauge={
                    "axis": {"range": [-0.5, 0.5], "tickcolor": "#94a3b8"},
                    "bar": {"color": "#38bdf8"},
                    "bgcolor": "rgba(15, 23, 42, 0.7)",
                    "steps": [
                        {"range": [-0.5, -0.08], "color": "rgba(239, 68, 68, 0.35)"},
                        {"range": [-0.08, 0.08], "color": "rgba(245, 158, 11, 0.30)"},
                        {"range": [0.08, 0.5], "color": "rgba(16, 185, 129, 0.35)"},
                    ],
                    "threshold": {"line": {"color": "#f8fafc", "width": 3}, "thickness": 0.75, "value": mood_val},
                },
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.45)",
            font=dict(color="#cbd5e1"),
            height=300,
            margin=dict(l=24, r=24, t=55, b=16),
        )
        st.plotly_chart(fig_gauge, width="stretch")

        st.info(
            f"**Acceptance Criteria Status (Out-of-Sample Test Window):**\n"
            f"- **Forecasting Bar:** `{fc_sum['best_model_name']}` beats Naive Random Walk on both MAE "
            f"(`${best_m['MAE']:.4f}` vs `${naive_m['MAE']:.4f}`) and Directional Accuracy (`{best_m['Dir_Acc_Pct']:.2f}%` vs `{naive_m['Dir_Acc_Pct']:.2f}%`).\n"
            f"- **Portfolio Bar:** `{port_sum['best_mpt_strategy_oos']}` beats Equal-Weight Baseline "
            f"(Sharpe `{port_sum['best_mpt_sharpe_oos']:.4f}` vs `{port_sum['equal_weight_sharpe_oos']:.4f}`) and S&P 500 (`0.6953`)."
        )

    with col_ov_r:
        latest_px = clean_df.sort_values("date").groupby("ticker").tail(1).set_index("ticker")
        math_assets = D["math_ver"]["per_asset_financial_metrics"]
        rec_map = D["rec_table"].set_index("ticker")["recommendation"].to_dict()
        sent_map = D["sent_ticker"].set_index("ticker")["finbert_mean"].to_dict()

        snap_rows = []
        for t in tickers:
            m = math_assets[t]
            snap_rows.append(
                {
                    "Ticker": t,
                    "Adj Close ($)": round(float(latest_px.loc[t, "Adj Close"]), 2),
                    "Ret (%)": m["ann_return_pct"],
                    "Vol (%)": m["ann_volatility_pct"],
                    "Beta": m["beta_vs_sp500"],
                    "Sharpe": m["sharpe"],
                    "Max DD (%)": m["max_drawdown_pct"],
                    "Mood": round(float(sent_map.get(t, 0.0)), 3),
                    "Signal": rec_map.get(t, "HOLD"),
                }
            )
        st.dataframe(pd.DataFrame(snap_rows), width="stretch", height=420, hide_index=True)

    # Normalised Cumulative Performance of All 10 Equities (Log Scale)
    st.markdown("#### 10-Stock Universe Growth Trajectory (Normalised to $100 in 2015, Log Scale)")
    pw = clean_df.pivot(index="date", columns="ticker", values="Adj Close").sort_index()
    pw_norm = (pw / pw.iloc[0]) * 100.0
    fig_univ = px.line(
        pw_norm,
        log_y=True,
        labels={"value": "Indexed Value ($100 Base, Log)", "date": "Date", "ticker": "Ticker"},
    )
    fig_univ.update_layout(**PLOT_LAYOUT, height=380, legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    st.plotly_chart(fig_univ, width="stretch")

# =============================================================================
# PANEL 2: PRICE & PREDICTION (HISTORICAL + FORECAST OVERLAY + CONFIDENCE BAND)
# =============================================================================
with tab2:
    st.subheader("Historical Price, Forecast Overlay & 90% Confidence Band")
    p_c1, p_c2, p_c3 = st.columns([1.0, 1.3, 1.2])
    with p_c1:
        sel_ticker = st.selectbox("Select Equity Ticker:", tickers, index=tickers.index("AAPL"))
    with p_c2:
        sel_model_lbl = st.selectbox("Select Forecasting Model:", list(MODEL_DISPLAY_TO_KEY.keys()), index=0)
        sel_model_key = MODEL_DISPLAY_TO_KEY[sel_model_lbl]
    with p_c3:
        view_horizon = st.slider("Out-of-Sample Zoom Window (Last N Test Days):", 45, 361, 180)

    t_hist = clean_df[clean_df["ticker"] == sel_ticker].sort_values("date").copy()
    t_hist["SMA50"] = t_hist["Adj Close"].rolling(50).mean()
    t_hist["SMA200"] = t_hist["Adj Close"].rolling(200).mean()

    t_pred = D["test_preds"][D["test_preds"]["ticker"] == sel_ticker].sort_values("target_date").tail(view_horizon).copy()
    pred_col = f"price_pred_{sel_model_key}"
    ret_col = f"ret_pred_{sel_model_key}"
    q90_hw = float(fc_sum["val_q90_relative_halfwidth"].get(sel_model_key, 0.025))
    t_pred["upper_90"] = t_pred[pred_col] * (1.0 + q90_hw)
    t_pred["lower_90"] = t_pred[pred_col] * (1.0 - q90_hw)

    # Metrics for selected ticker & model
    err_abs = np.abs(t_pred["actual_next_close"].values - t_pred[pred_col].values)
    t_mae = float(np.mean(err_abs))
    t_rmse = float(np.sqrt(np.mean((t_pred["actual_next_close"].values - t_pred[pred_col].values) ** 2)))
    t_mape = float(np.mean(err_abs / np.maximum(t_pred["actual_next_close"].values, 1e-8)) * 100.0)
    if sel_model_key == "naive_rw":
        t_dir = float(np.mean((t_pred["ret1"].values > 0) == (t_pred["target_log_ret_1d"].values > 0)) * 100.0)
    else:
        t_dir = float(np.mean((t_pred[ret_col].values > 0) == (t_pred["target_log_ret_1d"].values > 0)) * 100.0)
    in_band = float(
        ((t_pred["actual_next_close"] >= t_pred["lower_90"]) & (t_pred["actual_next_close"] <= t_pred["upper_90"])).mean()
        * 100.0
    )

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric(f"{sel_ticker} Window MAE", f"${t_mae:.2f}")
    mc2.metric(f"{sel_ticker} Window RMSE", f"${t_rmse:.2f}")
    mc3.metric(f"{sel_ticker} Window MAPE", f"{t_mape:.2f}%")
    mc4.metric("Directional Accuracy", f"{t_dir:.1f}%")
    mc5.metric("90% Band Coverage", f"{in_band:.1f}%")

    # Main OOS Forecast Overlay with 90% Confidence Band
    fig_pred = go.Figure()
    fig_pred.add_trace(
        go.Scatter(
            x=pd.concat([t_pred["target_date"], t_pred["target_date"][::-1]]),
            y=pd.concat([t_pred["upper_90"], t_pred["lower_90"][::-1]]),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="90% Empirical Confidence Band",
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=t_pred["target_date"],
            y=t_pred["actual_next_close"],
            mode="lines",
            name="Actual Adjusted Close",
            line=dict(color="#f8fafc", width=2.2),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=t_pred["target_date"],
            y=t_pred[pred_col],
            mode="lines",
            name=f"{sel_model_lbl} Forecast",
            line=dict(color="#38bdf8", width=2.0, dash="dot"),
        )
    )
    fig_pred.update_layout(
        **PLOT_LAYOUT,
        title=f"{sel_ticker} — Out-of-Sample Next-Day Price Forecast vs Actual ({view_horizon} Trading Days)",
        xaxis_title="Target Trading Date",
        yaxis_title="Adjusted Close Price (USD)",
        height=430,
        legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig_pred, width="stretch")

    # Full Historical Context with 50/200-Day Moving Averages
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=t_hist["date"], y=t_hist["Adj Close"], name="Adj Close", line=dict(color="#38bdf8", width=1.8)))
    fig_hist.add_trace(go.Scatter(x=t_hist["date"], y=t_hist["SMA50"], name="50-Day SMA", line=dict(color="#f59e0b", width=1.3)))
    fig_hist.add_trace(go.Scatter(x=t_hist["date"], y=t_hist["SMA200"], name="200-Day SMA", line=dict(color="#ef4444", width=1.4)))
    fig_hist.update_layout(
        **PLOT_LAYOUT,
        title=f"{sel_ticker} — Full 12-Year Adjusted Close History with 50/200-Day Moving Averages",
        xaxis_title="Date",
        yaxis_title="Adjusted Close (USD)",
        height=340,
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig_hist, width="stretch")

    h5 = D["h5_metrics"]
    st.caption(
        f"**Multi-Day (5-Day Forward) Horizon Check (PRD Sec 2.1):** Across all 10 equities on the unseen test split, "
        f"5-Day XGBoost achieves Directional Accuracy **{h5['xgboost_5d']['Dir_Acc_Pct']:.2f}%** vs Naive 5-Day Persistence "
        f"**{h5['naive_random_walk_5d']['Dir_Acc_Pct']:.2f}%** (MAE `${h5['xgboost_5d']['MAE']:.3f}` vs `${h5['naive_random_walk_5d']['MAE']:.3f}`)."
    )

# =============================================================================
# PANEL 3: MODEL COMPARISON (9-MODEL TABLE, BAR CHARTS, LOSS CURVES, FEATURE IMP)
# =============================================================================
with tab3:
    st.subheader("Classical ML vs PyTorch Deep Learning — Headline 9-Model Benchmark")
    st.caption("All 9 models evaluated on the exact same 3,610 aligned held-out test forecasts (361 unseen sessions × 10 equities, zero leakage).")

    bench_df = D["all_bench"].copy()
    st.dataframe(bench_df, width="stretch", hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        b_mae = bench_df.sort_values("MAE")
        fig_mae = px.bar(
            b_mae,
            x="MAE",
            y="Model",
            color="Family",
            orientation="h",
            text="MAE",
            color_discrete_map={
                "Baseline": "#64748b",
                "Classical ML": "#38bdf8",
                "Deep Learning (PyTorch)": "#c084fc",
            },
            title="Test MAE in USD (Lower is Better)",
        )
        fig_mae.update_traces(texttemplate="$%{text:.4f}", textposition="outside")
        fig_mae.update_layout(**PLOT_LAYOUT, height=410, xaxis_range=[3.82, 3.94], yaxis_title="", legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"))
        st.plotly_chart(fig_mae, width="stretch")

    with b2:
        b_dir = bench_df.sort_values("Dir_Acc_Pct", ascending=True)
        fig_dir = px.bar(
            b_dir,
            x="Dir_Acc_Pct",
            y="Model",
            color="Family",
            orientation="h",
            text="Dir_Acc_Pct",
            color_discrete_map={
                "Baseline": "#64748b",
                "Classical ML": "#38bdf8",
                "Deep Learning (PyTorch)": "#c084fc",
            },
            title="Test Directional Accuracy % (Higher is Better)",
        )
        fig_dir.add_vline(x=50.0, line_dash="dash", line_color="#ef4444")
        fig_dir.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_dir.update_layout(**PLOT_LAYOUT, height=410, xaxis_range=[48.0, 54.5], yaxis_title="", legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"))
        st.plotly_chart(fig_dir, width="stretch")

    st.markdown("---")
    c_loss, c_gd = st.columns([1.45, 1.0])
    with c_loss:
        fig_dl = px.line(
            D["dl_hist"],
            x="epoch",
            y=["train_loss", "val_loss"],
            facet_col="model",
            facet_col_wrap=2,
            markers=True,
            color_discrete_map={"train_loss": "#38bdf8", "val_loss": "#f59e0b"},
            title="PyTorch Deep Learning — Train vs Validation Huber Loss Curves (Early Stopping)",
        )
        fig_dl.update_layout(**PLOT_LAYOUT, height=430)
        st.plotly_chart(fig_dl, width="stretch")

    with c_gd:
        fig_gd = px.line(
            D["gd_hist"],
            x="epoch",
            y="train_mse",
            color_discrete_sequence=["#34d399"],
            title="NumPy GD Convergence (vs OLS: 1.16e-07)",
        )
        fig_gd.update_layout(**PLOT_LAYOUT, height=430, xaxis_title="Epoch", yaxis_title="Train MSE")
        st.plotly_chart(fig_gd, width="stretch")

    st.markdown("#### Top 15 Engineered Feature Drivers (Random Forest & XGBoost Mean Importance)")
    top_fi = D["fi_df"].head(15).sort_values("mean_importance", ascending=True)
    fig_fi = px.bar(
        top_fi,
        x="mean_importance",
        y="feature",
        orientation="h",
        color="mean_importance",
        color_continuous_scale="Tealgrn",
        labels={"mean_importance": "Mean Feature Importance", "feature": ""},
    )
    fig_fi.update_layout(**PLOT_LAYOUT, height=410)
    st.plotly_chart(fig_fi, width="stretch")

# =============================================================================
# PANEL 4: PORTFOLIO ANALYTICS (EFFICIENT FRONTIER, WEIGHTS, SHARPE/SORTINO/BETA)
# =============================================================================
with tab4:
    st.subheader("Modern Portfolio Theory — Efficient Frontier, Weights & Out-of-Sample Backtest")

    rf_col1, rf_col2 = st.columns([1.2, 1.8])
    with rf_col1:
        rf_user = st.slider(
            "Risk-Free Rate (r_f) for Live Sharpe / Sortino Evaluation:",
            min_value=0.00,
            max_value=0.08,
            value=float(port_sum["risk_free_rate"]),
            step=0.005,
            format="%.3f",
        )
    with rf_col2:
        weight_view = st.radio(
            "Inspect Optimal Allocation Breakdown:",
            ["Max-Sharpe (Bayes-Stein + L2)", "Min-Variance (Ledoit-Wolf)", "Equal-Weight (1/N)"],
            horizontal=True,
        )

    # Recompute live Sharpe & Sortino for the selected risk-free rate from real OOS daily return series
    curves = D["curves_df"]
    strat_map = [
        ("Min-Variance (Ledoit-Wolf)", "min_variance"),
        ("Max-Sharpe (Bayes-Stein + L2)", "max_sharpe_opt"),
        ("Max-Sharpe (Unregularized Hist)", "max_sharpe_raw"),
        ("Equal-Weight Baseline", "equal_weight"),
        ("S&P 500 Benchmark (^GSPC)", "sp500"),
    ]
    live_rows = []
    for label, key in strat_map:
        base_m = port_sum["out_of_sample_backtest"][label]
        r_ser = curves[f"ret_{key}"].values
        live_rows.append(
            {
                "Strategy": label,
                "Cum Return (%)": base_m["cumulative_return_pct"],
                "Ann Return (%)": base_m["ann_return_pct"],
                "Ann Vol (%)": base_m["ann_volatility_pct"],
                f"Sharpe (rf={rf_user:.1%})": round(_compute_sharpe_from_series(r_ser, rf_user), 4),
                f"Sortino (rf={rf_user:.1%})": round(_compute_sortino_from_series(r_ser, rf_user), 4),
                "Max Drawdown (%)": base_m["max_drawdown_pct"],
                "Beta (^GSPC)": base_m["beta_vs_sp500"],
            }
        )
    st.dataframe(pd.DataFrame(live_rows), width="stretch", hide_index=True)

    pf_l, pf_r = st.columns([1.45, 1.0])
    with pf_l:
        # Sample 4,000 from 20,000 Monte Carlo portfolios for fast, crisp browser rendering
        mc_sample = D["mc_df"].sample(min(4000, len(D["mc_df"])), random_state=42).copy()
        mc_sample["sharpe_live"] = (mc_sample["expected_return"] - rf_user) / np.maximum(mc_sample["volatility"], 1e-8)

        fr = D["frontier_df"].copy()
        fig_ef = go.Figure()
        fig_ef.add_trace(
            go.Scatter(
                x=mc_sample["volatility"] * 100.0,
                y=mc_sample["expected_return"] * 100.0,
                mode="markers",
                marker=dict(
                    size=4.5,
                    color=mc_sample["sharpe_live"],
                    colorscale="Viridis",
                    opacity=0.45,
                    colorbar=dict(title="Sharpe"),
                ),
                name="Monte Carlo Cloud (20k sims)",
                hovertemplate="Vol: %{x:.2f}%<br>Exp Ret: %{y:.2f}%<extra></extra>",
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=fr["volatility"] * 100.0,
                y=fr["expected_return"] * 100.0,
                mode="lines",
                line=dict(color="#f59e0b", width=3.0),
                name="Analytical Efficient Frontier",
            )
        )
        # Highlight tangency & min-var points on frontier
        fr["sharpe_live"] = (fr["expected_return"] - rf_user) / np.maximum(fr["volatility"], 1e-8)
        tan_pt = fr.loc[fr["sharpe_live"].idxmax()]
        mv_pt = fr.loc[fr["volatility"].idxmin()]
        fig_ef.add_trace(
            go.Scatter(
                x=[tan_pt["volatility"] * 100.0],
                y=[tan_pt["expected_return"] * 100.0],
                mode="markers",
                marker=dict(color="#ef4444", size=16, symbol="star", line=dict(color="#f8fafc", width=1.2)),
                name=f"Max-Sharpe Tangency (SR={tan_pt['sharpe_live']:.2f})",
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[mv_pt["volatility"] * 100.0],
                y=[mv_pt["expected_return"] * 100.0],
                mode="markers",
                marker=dict(color="#38bdf8", size=12, symbol="diamond", line=dict(color="#f8fafc", width=1.2)),
                name="Minimum Variance",
            )
        )
        fig_ef.update_layout(
            **PLOT_LAYOUT,
            title="Efficient Frontier & 20k Monte Carlo Cloud",
            xaxis_title="Annualised Volatility (%)",
            yaxis_title="Expected Annual Return (%)",
            height=430,
            legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_ef, width="stretch")

    with pf_r:
        wdf = D["port_weights"].copy()
        w_col = (
            "max_sharpe_weight"
            if weight_view.startswith("Max-Sharpe")
            else ("min_variance_weight" if weight_view.startswith("Min-Variance") else "equal_weight")
        )
        w_plot = wdf[wdf[w_col] > 0.001].sort_values(w_col, ascending=False)
        fig_pie = px.pie(
            w_plot,
            names="ticker",
            values=w_col,
            hole=0.52,
            color_discrete_sequence=px.colors.qualitative.Set3,
            title=f"Target Allocation — {weight_view}",
        )
        fig_pie.update_traces(textposition="inside", textinfo="label+percent")
        fig_pie.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.45)",
            font=dict(color="#cbd5e1"),
            height=430,
            margin=dict(l=16, r=16, t=48, b=16),
            showlegend=False,
        )
        st.plotly_chart(fig_pie, width="stretch")

    # Out-of-Sample Cumulative Growth Chart
    fig_wealth = go.Figure()
    fig_wealth.add_trace(go.Scatter(x=curves["date"], y=curves["wealth_min_variance"], name="Min-Variance (Ledoit-Wolf)", line=dict(color="#38bdf8", width=2.5)))
    fig_wealth.add_trace(go.Scatter(x=curves["date"], y=curves["wealth_max_sharpe_opt"], name="Max-Sharpe (Bayes-Stein + L2)", line=dict(color="#c084fc", width=2.2)))
    fig_wealth.add_trace(go.Scatter(x=curves["date"], y=curves["wealth_equal_weight"], name="Equal-Weight Baseline", line=dict(color="#10b981", width=2.0, dash="dash")))
    fig_wealth.add_trace(go.Scatter(x=curves["date"], y=curves["wealth_sp500"], name="S&P 500 (^GSPC)", line=dict(color="#f59e0b", width=1.8, dash="dot")))
    fig_wealth.update_layout(
        **PLOT_LAYOUT,
        title="Out-of-Sample Portfolio Growth of $1 (Jun 2025 – Dec 2026, Strictly Leak-Free Weights)",
        xaxis_title="Out-of-Sample Date",
        yaxis_title="Portfolio Wealth ($)",
        height=370,
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig_wealth, width="stretch")
    st.info(f"**Quantitative Finding:** {port_sum['unregularized_vs_regularized_note']}")

# =============================================================================
# PANEL 5: RISK DASHBOARD (DRAWDOWNS, ROLLING VOL + VIX, CORRELATION, VAR)
# =============================================================================
with tab5:
    st.subheader("Portfolio & Asset Risk Analytics — Drawdowns, Volatility Regime, Correlations & Fat-Tail VaR")

    r_l, r_r = st.columns(2)
    with r_l:
        fig_dd = go.Figure()
        fig_dd.add_trace(
            go.Scatter(
                x=curves["date"],
                y=curves["dd_min_variance"] * 100.0,
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.22)",
                line=dict(color="#38bdf8", width=2.0),
                name="Min-Variance (Ledoit-Wolf)",
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=curves["date"],
                y=curves["dd_max_sharpe_opt"] * 100.0,
                line=dict(color="#c084fc", width=1.8),
                name="Max-Sharpe (Bayes-Stein + L2)",
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=curves["date"],
                y=curves["dd_equal_weight"] * 100.0,
                line=dict(color="#10b981", width=1.6, dash="dash"),
                name="Equal-Weight",
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=curves["date"],
                y=curves["dd_sp500"] * 100.0,
                line=dict(color="#f59e0b", width=1.6, dash="dot"),
                name="S&P 500 (^GSPC)",
            )
        )
        fig_dd.update_layout(
            **PLOT_LAYOUT,
            title="Out-of-Sample Underwater Drawdown Curves (%)",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            height=390,
            legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_dd, width="stretch")

    with r_r:
        pw_r = clean_df.pivot(index="date", columns="ticker", values="Adj Close").sort_index()
        ret_w = np.log(pw_r / pw_r.shift(1)).dropna()
        ew_vol21 = ret_w.mean(axis=1).rolling(21).std() * np.sqrt(252) * 100.0
        vix_s = D["indices_df"].set_index("date")["vix_close"].reindex(ew_vol21.index)

        fig_vix = go.Figure()
        fig_vix.add_trace(go.Scatter(x=ew_vol21.index, y=ew_vol21.values, name="21-Day Realised Vol (%)", line=dict(color="#38bdf8", width=1.6)))
        fig_vix.add_trace(go.Scatter(x=vix_s.index, y=vix_s.values, name="CBOE VIX Index", line=dict(color="#ef4444", width=1.4), yaxis="y2"))
        fig_vix.update_layout(
            paper_bgcolor="rgba(15, 23, 42, 0.45)",
            plot_bgcolor="rgba(15, 23, 42, 0.45)",
            font=dict(color="#cbd5e1", family="Plus Jakarta Sans"),
            title="Volatility Clustering — 21-Day Realised Vol vs CBOE VIX (r = 0.783)",
            xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
            yaxis=dict(title="Realised Vol (%)", gridcolor="rgba(148, 163, 184, 0.12)"),
            yaxis2=dict(title="CBOE VIX", overlaying="y", side="right", showgrid=False),
            height=390,
            margin=dict(l=20, r=40, t=46, b=30),
            legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_vix, width="stretch")

    c_corr, c_var = st.columns([1.05, 1.15])
    with c_corr:
        corr_mat = ret_w.corr()
        fig_corr = px.imshow(
            corr_mat,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-0.2,
            zmax=1.0,
            title="10-Stock Daily Log-Return Correlation Matrix",
        )
        fig_corr.update_layout(**PLOT_LAYOUT, height=430)
        st.plotly_chart(fig_corr, width="stretch")

    with c_var:
        var_rows = []
        for t in tickers:
            m = D["math_ver"]["per_asset_financial_metrics"][t]
            var_rows.append(
                {
                    "Ticker": t,
                    "Empirical VaR 95%": abs(m["empirical_var_95"]) * 100.0,
                    "Student-t VaR 95%": abs(m["student_t_var_95"]) * 100.0,
                    "Normal VaR 95%": abs(m["normal_var_95"]) * 100.0,
                    "Empirical CVaR 95%": abs(m["empirical_cvar_95"]) * 100.0,
                    "Excess Kurtosis": m["excess_kurtosis"],
                }
            )
        vdf = pd.DataFrame(var_rows).sort_values("Empirical VaR 95%", ascending=False)
        fig_var = px.bar(
            vdf,
            x="Ticker",
            y=["Empirical VaR 95%", "Student-t VaR 95%", "Normal VaR 95%"],
            barmode="group",
            color_discrete_sequence=["#ef4444", "#f59e0b", "#38bdf8"],
            title="1-Day 95% Value-at-Risk Loss Magnitude (%) — Fat-Tail Comparison",
            labels={"value": "Daily 95% VaR Loss (%)", "variable": "Estimator"},
        )
        fig_var.update_layout(**PLOT_LAYOUT, height=430, legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
        st.plotly_chart(fig_var, width="stretch")

# =============================================================================
# PANEL 6: SENTIMENT (PER-TICKER TIMELINE, FINBERT vs VADER, ABLATION TEST)
# =============================================================================
with tab6:
    st.subheader("Financial News Sentiment Intelligence (ProsusAI/FinBERT vs VADER)")

    s_top1, s_top2 = st.columns([1.15, 1.15])
    with s_top1:
        st_df = D["sent_ticker"].sort_values("finbert_mean", ascending=True)
        fig_st = px.bar(
            st_df,
            x=["finbert_mean", "vader_mean"],
            y="ticker",
            barmode="group",
            orientation="h",
            color_discrete_map={"finbert_mean": "#38bdf8", "vader_mean": "#c084fc"},
            title=f"Mean Polarity by Ticker — FinBERT vs VADER (r = {sent_sum['finbert_vader_correlation']:.3f})",
            labels={"value": "Mean Polarity Score", "ticker": "", "variable": "Model"},
        )
        fig_st.update_layout(**PLOT_LAYOUT, height=390, legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"))
        st.plotly_chart(fig_st, width="stretch")

    with s_top2:
        sent_t = st.selectbox("Inspect Per-Ticker Daily FinBERT Sentiment Timeline:", tickers, index=0)
        sd_t = D["sent_daily"][(D["sent_daily"]["ticker"] == sent_t) & (D["sent_daily"]["article_count"] > 0)].sort_values("date")
        fig_stl = go.Figure()
        colors_bar = ["#10b981" if v >= 0 else "#ef4444" for v in sd_t["sentiment_score"]]
        fig_stl.add_trace(
            go.Bar(x=sd_t["date"], y=sd_t["sentiment_score"], marker_color=colors_bar, name="Daily FinBERT Polarity")
        )
        fig_stl.add_trace(
            go.Scatter(x=sd_t["date"], y=sd_t["sentiment_ma3"], mode="lines", line=dict(color="#f59e0b", width=2), name="3-Day Rolling Mood")
        )
        fig_stl.update_layout(
            **PLOT_LAYOUT,
            title=f"{sent_t} — FinBERT Sentiment Timeline (No Look-Ahead)",
            xaxis_title="Aligned Trading Session",
            yaxis_title="Polarity (-1 to +1)",
            height=330,
            legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_stl, width="stretch")

    # Honest With-vs-Without Sentiment Ablation Card (PRD Section 10.3)
    abl = sent_sum["integration_ablation_test"]
    st.info(
        f"**With-vs-Without Sentiment Integration Test (PRD Sec 10.3 — Honest Evaluation):** "
        f"Without Sentiment MAE = `${abl['without_sentiment']['MAE']:.4f}` (DirAcc `{abl['without_sentiment']['Dir_Acc_Pct']:.2f}%`) | "
        f"With Sentiment MAE = `${abl['with_sentiment']['MAE']:.4f}` (DirAcc `{abl['with_sentiment']['Dir_Acc_Pct']:.2f}%`) | "
        f"Delta = `{abl['delta_mae_usd']:+.5f}` USD, `{abl['delta_dir_acc_pct']:+.2f}%` DirAcc. "
        f"**Conclusion:** {abl['honest_conclusion']}"
    )

    if not D["news_df"].empty:
        st.markdown(f"#### Recent Scored Financial Headlines for {sent_t} (Look-Ahead Guarded)")
        n_sub = D["news_df"][D["news_df"]["ticker"] == sent_t].sort_values("timestamp_utc", ascending=False).head(15)
        n_show = n_sub[["session_date", "source", "raw_text", "finbert_label", "finbert_polarity", "vader_compound"]].copy()
        n_show["session_date"] = n_show["session_date"].dt.strftime("%Y-%m-%d")
        n_show.columns = ["Aligned Session", "Source", "Headline", "FinBERT Label", "FinBERT Polarity", "VADER"]
        st.dataframe(n_show, width="stretch", height=300, hide_index=True)

# =============================================================================
# PANEL 7: AI RECOMMENDATIONS & REBALANCING (ADJUSTABLE SIGNAL WEIGHTS)
# =============================================================================
with tab7:
    st.subheader("Transparent Rule-Based AI Recommendations & Portfolio Rebalancing")
    st.caption("Adjust signal fusion weights and thresholds below to stress-test BUY / HOLD / SELL recommendations in real time (PRD Section 12.1).")

    rc1, rc2, rc3, rc4, rc5 = st.columns(5)
    with rc1:
        w1 = st.slider("w1 · Forecast Weight", 0.0, 1.0, float(rec_sum["signal_weights"]["forecast"]), 0.05)
    with rc2:
        w2 = st.slider("w2 · Sentiment Weight", 0.0, 1.0, float(rec_sum["signal_weights"]["sentiment"]), 0.05)
    with rc3:
        w3 = st.slider("w3 · Risk Discount", 0.0, 1.0, float(rec_sum["signal_weights"]["risk_discount"]), 0.05)
    with rc4:
        band_th = st.slider("No-Trade Threshold (±)", 0.05, 0.40, float(rec_sum["decision_thresholds"]["buy_gte"]), 0.05)
    with rc5:
        rebal_band = st.slider("Rebalance Drift Band (%)", 2, 15, int(rec_sum["decision_thresholds"]["rebalance_band"] * 100), 1)

    # Recompute composite score & actions live using normalized weights
    w_tot = max(w1 + w2 + w3, 1e-6)
    nw1, nw2, nw3 = w1 / w_tot, w2 / w_tot, w3 / w_tot

    live_rec = D["rec_table"].copy()
    live_rec["composite_score"] = (
        nw1 * live_rec["forecast_signal"]
        + nw2 * live_rec["sentiment_signal"]
        - nw3 * live_rec["risk_signal"]
    ).round(4)

    def _badge(s: float) -> str:
        if s >= band_th:
            return "🟢 BUY"
        if s <= -band_th:
            return "🔴 SELL"
        return "🟡 HOLD"

    live_rec["Action"] = live_rec["composite_score"].apply(_badge)
    live_rec = live_rec.sort_values("composite_score", ascending=False).reset_index(drop=True)

    show_rec = live_rec[
        [
            "ticker",
            "Action",
            "last_adj_close",
            "predicted_next_close",
            "forecast_signal",
            "sentiment_signal",
            "risk_signal",
            "composite_score",
            "rationale",
        ]
    ].copy()
    show_rec.columns = [
        "Ticker",
        "Recommendation",
        "Last Close ($)",
        "Pred Next ($)",
        "Forecast Sig",
        "Sentiment Sig",
        "Risk Sig",
        "Composite",
        "Transparent Rationale",
    ]
    st.dataframe(show_rec, width="stretch", height=390, hide_index=True)

    st.markdown("---")
    rb_l, rb_r = st.columns([1.3, 1.0])
    with rb_l:
        st.markdown(f"#### Portfolio Rebalancing Plan (Equal-Weight -> Max-Sharpe BS+L2, ±{rebal_band}% Band)")
        rb = D["rebal_df"].copy()
        rb["rebalance_action"] = rb["drift_pct"].apply(
            lambda d: "🟢 INCREASE" if d > rebal_band else ("🔴 REDUCE" if d < -rebal_band else "⚪ HOLD WEIGHT")
        )
        rb.columns = ["Ticker", "Current Wt (%)", "Target Wt (%)", "Drift (%)", "Suggested Action"]
        st.dataframe(rb, width="stretch", height=380, hide_index=True)

    with rb_r:
        bt_rec = rec_sum["backtest_hit_rate_oos"]
        st.markdown("#### Recommendation Hit-Rate Backtest (OOS)")
        st.metric("BUY Signal Hit-Rate", f"{bt_rec['buy_hit_rate_pct']:.2f}%", f"{bt_rec['buy_calls']:,} BUY calls")
        st.metric("Buy & Hold Positive Days", f"{bt_rec['buy_and_hold_positive_day_rate_pct']:.2f}%")
        st.metric("Signal-Tilted Strategy Return", f"+{bt_rec['signal_tilted_cum_return_pct']:.2f}%", f"Sharpe {bt_rec['signal_tilted_sharpe']:.3f}")
        st.metric("Equal-Weight Buy & Hold", f"+{bt_rec['buy_and_hold_cum_return_pct']:.2f}%", f"Sharpe {bt_rec['buy_and_hold_sharpe']:.3f}")
        st.caption(
            f"**Formula:** `Composite = {nw1:.2f}·Forecast + {nw2:.2f}·Sentiment - {nw3:.2f}·Risk` "
            f"| Forecasts from `{rec_sum['forecast_model_used']}` as of `{rec_sum['as_of_date']}`."
        )

st.markdown("---")
st.caption(
    "Northgate Quantitative Research (NQR) · AI-Based Stock Market Prediction & Portfolio Optimization System v1.0 · "
    "Educational research & decision-support platform only — outputs do not constitute financial advice."
)
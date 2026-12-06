"""PRD Section 7: From-Scratch Financial Mathematics, Risk Inference & Manual Gradient Descent."""
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import ensure_parent_dir, load_config, set_global_seed, setup_logger

logger = setup_logger("MathFoundations")

TRADING_DAYS = 252


# =============================================================================
# 7.1 RETURNS & RISK (FROM FIRST PRINCIPLES)
# =============================================================================
def simple_returns(prices: np.ndarray) -> np.ndarray:
    """r_t = (P_t - P_{t-1}) / P_{t-1}."""
    p = np.asarray(prices, dtype=np.float64)
    return (p[1:] - p[:-1]) / p[:-1]


def log_returns(prices: np.ndarray) -> np.ndarray:
    """R_t = ln(P_t / P_{t-1})."""
    p = np.asarray(prices, dtype=np.float64)
    return np.log(p[1:] / p[:-1])


def sample_mean(x: np.ndarray) -> float:
    """mu = (1/n) * sum(x_i)."""
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sum(arr) / len(arr))


def sample_variance(x: np.ndarray, ddof: int = 1) -> float:
    """sigma^2 = (1/(n - ddof)) * sum((x_i - mu)^2)."""
    arr = np.asarray(x, dtype=np.float64)
    mu = sample_mean(arr)
    return float(np.sum((arr - mu) ** 2) / (len(arr) - ddof))


def sample_std(x: np.ndarray, ddof: int = 1) -> float:
    """sigma = sqrt(sigma^2)."""
    return float(np.sqrt(sample_variance(x, ddof=ddof)))


def annualise_return(daily_mean: float, periods: int = TRADING_DAYS) -> float:
    """mu_ann = mu_daily * 252."""
    return float(daily_mean * periods)


def annualise_volatility(daily_std: float, periods: int = TRADING_DAYS) -> float:
    """sigma_ann = sigma_daily * sqrt(252)."""
    return float(daily_std * np.sqrt(periods))


# =============================================================================
# 7.2 COVARIANCE, CORRELATION & CAPM BETA (FROM FIRST PRINCIPLES)
# =============================================================================
def covariance_matrix_scratch(returns_matrix: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Compute sample covariance matrix Sigma = (X_c^T X_c) / (n - ddof)."""
    X = np.asarray(returns_matrix, dtype=np.float64)
    n = X.shape[0]
    means = np.sum(X, axis=0, keepdims=True) / n
    centered = X - means
    return (centered.T @ centered) / (n - ddof)


def correlation_matrix_scratch(returns_matrix: np.ndarray) -> np.ndarray:
    """Compute correlation matrix rho_ij = Cov(i,j) / (sigma_i * sigma_j)."""
    cov = covariance_matrix_scratch(returns_matrix, ddof=1)
    stds = np.sqrt(np.diag(cov))
    denom = np.outer(stds, stds)
    return np.clip(np.where(denom > 0, cov / denom, 0.0), -1.0, 1.0)


def compute_beta(asset_returns: np.ndarray, market_returns: np.ndarray) -> float:
    """CAPM Beta: beta_i = Cov(r_i, r_m) / Var(r_m)."""
    ra = np.asarray(asset_returns, dtype=np.float64)
    rm = np.asarray(market_returns, dtype=np.float64)
    cov_mat = covariance_matrix_scratch(np.column_stack([ra, rm]), ddof=1)
    return float(cov_mat[0, 1] / (cov_mat[1, 1] + 1e-15))


# =============================================================================
# 7.3 PORTFOLIO LINEAR ALGEBRA
# =============================================================================
def portfolio_return(weights: np.ndarray, expected_returns: np.ndarray) -> float:
    """mu_p = w^T mu."""
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(expected_returns, dtype=np.float64)
    return float(w @ mu)


def portfolio_variance(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """sigma_p^2 = w^T Sigma w."""
    w = np.asarray(weights, dtype=np.float64)
    S = np.asarray(cov_matrix, dtype=np.float64)
    return float(w @ S @ w)


def portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """sigma_p = sqrt(w^T Sigma w)."""
    return float(np.sqrt(max(portfolio_variance(weights, cov_matrix), 0.0)))


# =============================================================================
# 7.4 & 7.6 RISK-ADJUSTED METRICS, FAT-TAIL VAR & BLOCK BOOTSTRAP CI
# =============================================================================
def sharpe_ratio(
    daily_returns: np.ndarray, risk_free_rate: float = 0.04, periods: int = TRADING_DAYS
) -> float:
    """Annualised Sharpe Ratio = (mu_ann - r_f) / sigma_ann."""
    r = np.asarray(daily_returns, dtype=np.float64)
    mu_ann = annualise_return(sample_mean(r), periods)
    sig_ann = annualise_volatility(sample_std(r), periods)
    return float((mu_ann - risk_free_rate) / (sig_ann + 1e-12))


def sortino_ratio(
    daily_returns: np.ndarray, risk_free_rate: float = 0.04, periods: int = TRADING_DAYS
) -> float:
    """Annualised Sortino Ratio penalising only downside deviations below daily r_f."""
    r = np.asarray(daily_returns, dtype=np.float64)
    rf_daily = risk_free_rate / periods
    downside = np.minimum(r - rf_daily, 0.0)
    downside_std_ann = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods))
    mu_ann = annualise_return(sample_mean(r), periods)
    return float((mu_ann - risk_free_rate) / (downside_std_ann + 1e-12))


def max_drawdown(daily_returns: np.ndarray) -> float:
    """Max drawdown = min_t (V_t / max_{s<=t} V_s - 1), returned as negative fraction."""
    r = np.asarray(daily_returns, dtype=np.float64)
    wealth = np.cumprod(1.0 + r)
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = (wealth / running_peak) - 1.0
    return float(np.min(drawdowns))


def calmar_ratio(daily_returns: np.ndarray, periods: int = TRADING_DAYS) -> float:
    """Calmar Ratio = Annualised Return / |Max Drawdown|."""
    r = np.asarray(daily_returns, dtype=np.float64)
    n_years = len(r) / periods
    cagr = float((np.prod(1.0 + r) ** (1.0 / max(n_years, 1e-6))) - 1.0)
    mdd = abs(max_drawdown(r))
    return float(cagr / (mdd + 1e-12))


def value_at_risk_suite(daily_returns: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    """Compute Empirical VaR, Normal Parametric VaR, Student-t Fat-Tail VaR, and Empirical CVaR."""
    r = np.asarray(daily_returns, dtype=np.float64)
    emp_var = float(np.percentile(r, alpha * 100.0))
    emp_cvar = float(np.mean(r[r <= emp_var])) if np.any(r <= emp_var) else emp_var

    mu = sample_mean(r)
    sd = sample_std(r)
    norm_var = float(stats.norm.ppf(alpha, loc=mu, scale=sd))

    # PRD Section 7.6: Student-t distribution for fat tails
    df_t, loc_t, scale_t = stats.t.fit(r)
    t_var = float(stats.t.ppf(alpha, df=df_t, loc=loc_t, scale=scale_t))

    return {
        "empirical_var_95": round(emp_var, 6),
        "normal_var_95": round(norm_var, 6),
        "student_t_var_95": round(t_var, 6),
        "student_t_df": round(float(df_t), 3),
        "empirical_cvar_95": round(emp_cvar, 6),
    }


def block_bootstrap_sharpe_ci(
    daily_returns: np.ndarray,
    risk_free_rate: float = 0.04,
    block_size: int = 21,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """PRD Section 7.6: Moving-block bootstrap confidence interval on Sharpe ratio."""
    rng = np.random.default_rng(seed)
    r = np.asarray(daily_returns, dtype=np.float64)
    n = len(r)
    n_blocks = int(np.ceil(n / block_size))
    max_start = max(n - block_size, 1)

    boot_sharpes = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sampled = np.concatenate([r[s : s + block_size] for s in starts])[:n]
        boot_sharpes[b] = sharpe_ratio(sampled, risk_free_rate=risk_free_rate)

    lo_pct = ((1.0 - ci) / 2.0) * 100.0
    hi_pct = (1.0 - (1.0 - ci) / 2.0) * 100.0
    return {
        "point_sharpe": round(sharpe_ratio(r, risk_free_rate=risk_free_rate), 4),
        "ci_lower_95": round(float(np.percentile(boot_sharpes, lo_pct)), 4),
        "ci_upper_95": round(float(np.percentile(boot_sharpes, hi_pct)), 4),
        "block_size_days": block_size,
        "n_bootstrap": n_boot,
    }


# =============================================================================
# 7.5 MANUAL GRADIENT DESCENT LINEAR REGRESSION (PRD LISTING 7.1)
# =============================================================================
def gd_linreg(
    X: np.ndarray, y: np.ndarray, lr: float = 0.02, epochs: int = 3000
) -> Tuple[np.ndarray, float, np.ndarray]:
    """From-scratch Gradient Descent Linear Regression verified against closed-form OLS."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n, d = X_arr.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    loss_history = np.empty(epochs, dtype=np.float64)

    for ep in range(epochs):
        yhat = X_arr @ w + b
        err = yhat - y_arr
        loss_history[ep] = float(np.mean(err ** 2))
        dw = (2.0 / n) * (X_arr.T @ err)
        db = (2.0 / n) * float(np.sum(err))
        w -= lr * dw
        b -= lr * db

    return w, b, loss_history


# =============================================================================
# VERIFICATION RUNNER (SCRATCH vs LIBRARIES ON REAL NORTHGATE DATA)
# =============================================================================
def run_math_verification(config_path: str = "config.yaml") -> Dict:
    """Verify all from-scratch financial maths and manual GD against NumPy/SciPy/sklearn."""
    config = load_config(config_path)
    seed = config["project"]["random_seed"]
    set_global_seed(seed)
    rf = config["portfolio"]["risk_free_rate"]

    clean_df = pd.read_parquet(config["paths"]["cleaned_panel"])
    indices_df = pd.read_parquet(config["paths"]["market_indices"])
    feat_df = pd.read_parquet(config["paths"]["features_panel"])

    # Pivot Adjusted Close prices to (dates x 10 tickers)
    price_wide = (
        clean_df.pivot(index="date", columns="ticker", values="Adj Close")
        .sort_index()
        .dropna()
    )
    tickers = list(price_wide.columns)

    # Simple & log returns from scratch vs pandas
    sr_scratch = np.column_stack([simple_returns(price_wide[t].values) for t in tickers])
    sr_pandas = price_wide.pct_change().dropna().to_numpy()
    max_sr_diff = float(np.max(np.abs(sr_scratch - sr_pandas)))

    lr_scratch = np.column_stack([log_returns(price_wide[t].values) for t in tickers])
    lr_pandas = np.log(price_wide / price_wide.shift(1)).dropna().to_numpy()
    max_lr_diff = float(np.max(np.abs(lr_scratch - lr_pandas)))

    # Covariance & Correlation from scratch vs NumPy
    cov_scratch = covariance_matrix_scratch(sr_scratch, ddof=1)
    cov_numpy = np.cov(sr_scratch, rowvar=False, ddof=1)
    max_cov_diff = float(np.max(np.abs(cov_scratch - cov_numpy)))

    corr_scratch = correlation_matrix_scratch(sr_scratch)
    corr_numpy = np.corrcoef(sr_scratch, rowvar=False)
    max_corr_diff = float(np.max(np.abs(corr_scratch - corr_numpy)))

    assert max_sr_diff < 1e-12, f"Simple return mismatch: {max_sr_diff}"
    assert max_lr_diff < 1e-12, f"Log return mismatch: {max_lr_diff}"
    assert max_cov_diff < 1e-12, f"Covariance mismatch: {max_cov_diff}"
    assert max_corr_diff < 1e-12, f"Correlation mismatch: {max_corr_diff}"

    # Per-ticker CAPM Beta & Risk Metrics (aligned with S&P 500 benchmark)
    mkt_prices = indices_df.set_index("date")["mkt_adj_close"].reindex(price_wide.index)
    mkt_sr = simple_returns(mkt_prices.values)

    per_asset_stats = {}
    for idx, t in enumerate(tickers):
        r_t = sr_scratch[:, idx]
        jb_stat, jb_p = stats.jarque_bera(r_t)
        per_asset_stats[t] = {
            "ann_return_pct": round(annualise_return(sample_mean(r_t)) * 100.0, 2),
            "ann_volatility_pct": round(annualise_volatility(sample_std(r_t)) * 100.0, 2),
            "beta_vs_sp500": round(compute_beta(r_t, mkt_sr), 4),
            "sharpe": round(sharpe_ratio(r_t, risk_free_rate=rf), 4),
            "sortino": round(sortino_ratio(r_t, risk_free_rate=rf), 4),
            "max_drawdown_pct": round(max_drawdown(r_t) * 100.0, 2),
            "calmar": round(calmar_ratio(r_t), 4),
            "skewness": round(float(stats.skew(r_t)), 4),
            "excess_kurtosis": round(float(stats.kurtosis(r_t)), 4),
            "jarque_bera_p": float(f"{jb_p:.3e}"),
            **value_at_risk_suite(r_t),
        }

    # Equal-weight portfolio linear algebra check + Block Bootstrap CI
    w_eq = np.ones(len(tickers)) / len(tickers)
    ew_daily = sr_scratch @ w_eq
    mu_vec_ann = np.array([annualise_return(sample_mean(sr_scratch[:, i])) for i in range(len(tickers))])
    cov_ann = cov_scratch * TRADING_DAYS
    ew_ret_la = portfolio_return(w_eq, mu_vec_ann)
    ew_vol_la = portfolio_volatility(w_eq, cov_ann)
    ew_vol_direct = annualise_volatility(sample_std(ew_daily))
    assert abs(ew_vol_la - ew_vol_direct) < 1e-10, "Portfolio quadratic form volatility mismatch!"

    ew_boot_ci = block_bootstrap_sharpe_ci(ew_daily, risk_free_rate=rf, seed=seed)

    # PRD Listing 7.1: Manual Gradient Descent vs sklearn closed-form OLS on real AAPL train split
    gd_cols = [
        "ret1",
        "ret5",
        "p_sma20",
        "p_sma50",
        "rsi14",
        "vol21",
        "bb_width",
        "vol_zscore20",
        "vix_close",
        "yield_spread_10y_3m",
        "mkt_ret1",
    ]
    aapl_train = feat_df[(feat_df["ticker"] == "AAPL") & (feat_df["split"] == "train")]
    X_raw = aapl_train[gd_cols].to_numpy(dtype=np.float64)
    y_raw = aapl_train["target_log_ret_1d"].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_raw)

    w_gd, b_gd, gd_losses = gd_linreg(X_sc, y_raw, lr=0.02, epochs=3500)
    ols = LinearRegression().fit(X_sc, y_raw)
    max_w_diff = float(np.max(np.abs(w_gd - ols.coef_)))
    b_diff = float(abs(b_gd - ols.intercept_))
    pred_diff = float(np.max(np.abs((X_sc @ w_gd + b_gd) - ols.predict(X_sc))))

    assert max_w_diff < 1e-4, f"GD weights did not converge closely to OLS: {max_w_diff}"
    assert b_diff < 1e-6, f"GD bias did not converge to OLS: {b_diff}"

    models_dir = Path(config["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"epoch": np.arange(1, len(gd_losses) + 1), "train_mse": gd_losses}).to_csv(
        models_dir / "gd_loss_history.csv", index=False
    )

    report = {
        "scratch_vs_library_max_abs_diffs": {
            "simple_returns_diff": max_sr_diff,
            "log_returns_diff": max_lr_diff,
            "covariance_matrix_diff": max_cov_diff,
            "correlation_matrix_diff": max_corr_diff,
            "portfolio_quadratic_vol_diff": abs(ew_vol_la - ew_vol_direct),
        },
        "gd_vs_sklearn_ols_verification": {
            "ticker": "AAPL (Train Split)",
            "features_used": gd_cols,
            "epochs": 3500,
            "learning_rate": 0.02,
            "initial_mse": round(float(gd_losses[0]), 8),
            "final_mse": round(float(gd_losses[-1]), 8),
            "max_abs_weight_diff": float(f"{max_w_diff:.3e}"),
            "abs_bias_diff": float(f"{b_diff:.3e}"),
            "max_abs_prediction_diff": float(f"{pred_diff:.3e}"),
        },
        "equal_weight_full_sample_check": {
            "ann_return_pct": round(ew_ret_la * 100.0, 2),
            "ann_volatility_pct": round(ew_vol_la * 100.0, 2),
            "max_drawdown_pct": round(max_drawdown(ew_daily) * 100.0, 2),
            "block_bootstrap_sharpe_95ci": ew_boot_ci,
        },
        "per_asset_financial_metrics": per_asset_stats,
    }

    out_path = models_dir / "math_verification.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 86)
    print("  NORTHGATE SECTION 7 — FROM-SCRATCH FINANCIAL MATH & GD VERIFICATION")
    print("=" * 86)
    print(f"Simple Returns Max Diff vs Pandas : {max_sr_diff:.2e}  [PASS]")
    print(f"Log Returns Max Diff vs Pandas    : {max_lr_diff:.2e}  [PASS]")
    print(f"Covariance Max Diff vs NumPy      : {max_cov_diff:.2e}  [PASS]")
    print(f"Correlation Max Diff vs NumPy     : {max_corr_diff:.2e}  [PASS]")
    print(f"Portfolio w^T Sigma w Vol Diff    : {abs(ew_vol_la - ew_vol_direct):.2e}  [PASS]")
    print(f"Manual GD vs sklearn OLS Weights  : max diff = {max_w_diff:.2e} | bias diff = {b_diff:.2e}  [PASS]")
    print(
        f"Equal-Weight Full-Sample Sharpe   : {ew_boot_ci['point_sharpe']:.3f} "
        f"(95% Block Bootstrap CI: [{ew_boot_ci['ci_lower_95']:.3f}, {ew_boot_ci['ci_upper_95']:.3f}])"
    )
    print("-" * 86)
    summary_df = pd.DataFrame(per_asset_stats).T[
        ["ann_return_pct", "ann_volatility_pct", "beta_vs_sp500", "sharpe", "max_drawdown_pct", "excess_kurtosis"]
    ]
    print(summary_df.to_string())
    print("=" * 86 + "\n")
    logger.info(f"Saved math verification ledger -> {out_path}")
    return report


if __name__ == "__main__":
    run_math_verification()

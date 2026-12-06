# Northgate AI Stock Market Prediction & Portfolio Optimization System
## Technical Research Report (PRD v1.0 Capstone Deliverable)

- **Commissioning Organisation:** Northgate Quantitative Research (NQR)
- **Author:** Akshit Raj
- **Date:** 2026-12-06
- **Equity Universe:** 10 US Large-Cap Equities (`AAPL, MSFT, JPM, XOM, JNJ, PG, NVDA, KO, CAT, HD`) + S&P 500 (`^GSPC`) + CBOE VIX (`^VIX`) + 4 FRED Macro Series
- **History Covered:** `2015-01-02` to `2026-12-04` (`2,999` trading sessions, ~12 years)

> **Disclaimer:** This system is an educational quantitative research and decision-support platform. None of its forecasts, allocations, or BUY/HOLD/SELL signals constitute financial or investment advice.

---

## 1. Executive Summary & Acceptance Criteria Audit
This capstone delivers an end-to-end, strictly leak-free quantitative pipeline linking multi-source market/macro ingestion, deterministic cleaning, 54-feature time-series engineering, classical ML and PyTorch deep learning benchmarking, FinBERT financial-news sentiment analysis, Ledoit-Wolf Modern Portfolio Theory optimization, a rule-based BUY/HOLD/SELL recommendation engine, and a 7-panel Streamlit command center.

| Official PRD Acceptance Criterion | Measured Out-of-Sample Result | Status |
| :--- | :--- | :---: |
| Best forecaster beats Naive Random Walk on MAE & Directional Accuracy | **LSTM**: MAE `$3.8664` vs `$3.8739`; DirAcc `52.13%` vs `49.86%` (+2.27%) | **PASS** |
| Sentiment integration honestly measured with vs. without | XGBoost Delta MAE `+0.00020` USD, Delta DirAcc `-0.09%` (honestly reported) | **PASS** |
| Optimized MPT portfolio beats Equal-Weight Baseline on OOS Sharpe | **Min-Variance (Ledoit-Wolf)** Sharpe `1.6840` vs Equal-Weight `1.6027` & S&P 500 `0.6953` | **PASS** |
| Reproducibility, from-scratch math & 7-panel dashboard | One-command `run_pipeline.py`, GD vs OLS diff `1.16e-07`, 5/5 pytest passing | **PASS** |

## 2. Data Engineering, Cleaning & Feature Store (Sections 3–5)
- **Adjusted Close Discipline:** All return and target computations rely exclusively on `Adj Close` to eliminate split and dividend jumps.
- **Zero Look-Ahead Cleaning:** Aligned all 12 Yahoo Finance symbols and 4 FRED series (`DGS10`, `DGS3MO`, `CPIAUCSL`, `UNRATE`) onto the canonical S&P 500 calendar (`2,999` sessions). Forward-filled short gaps only (`limit=3`, zero backfilling), asserted OHLC invariants on 100% of rows, and flagged return outliers (`|z| > 5`, `1.5x IQR`) without deleting genuine earnings shocks.
- **Feature Engineering & Split Discipline:** Built `54` strictly past features across 8 quantitative families (returns, trend, momentum, volatility, volume, calendar, macro/market, lags). Applied shared chronological splits (`Train: 2015-10-16 to 2023-07-28`, `Val: 2023-08-01 to 2025-04-01`, `Test: 2025-04-03 to 2026-12-03`) and purged 20 boundary rows so `target_date` never spills across split boundaries.

## 3. Exploratory Data Analysis & Decision Links (Section 6)
- Stationarity (ADF): 10/10 Adjusted Close price series fail stationarity (p > 0.05), whereas 10/10 daily log-return series are strongly stationary (p < 0.001). Decision: Forecast stationary next-day log returns and invert back to Adjusted Close price space.
- Fat Tails & Skewness: Average excess kurtosis across the universe is 9.26 (all Jarque-Bera p < 1e-10). Decision: Use Huber loss in Deep Learning models to resist return spikes, and report Empirical + Student-t VaR alongside volatility.
- Volatility Clustering & VIX: 21-day realised volatility co-moves strongly with CBOE VIX (r = 0.78). Decision: Retain VIX level/change/ratio, ATR(14), and Bollinger width as regime features.
- Cross-Asset Diversification: Mean pairwise return correlation is 0.36 (lowest pair JNJ-NVDA at r = 0.097). Decision: Multi-sector universe provides genuine variance reduction on the Markowitz Efficient Frontier.
- Regime Shifts (STL): Clear macro drawdown regimes (2020 pandemic crash, 2022 rate-hike cycle) appear in residuals. Decision: Enforce strictly chronological 70/15/15 splits and TimeSeriesSplit CV with zero shuffling.

## 4. From-Scratch Financial Mathematics & Manual Gradient Descent (Section 7)
- **First-Principles Verification:** Scratch implementations matched Pandas/NumPy to machine precision — Simple Returns (`1.11e-16`), Log Returns (`0.00e+00`), Covariance (`5.42e-20`), Correlation (`2.22e-16`), and Portfolio Quadratic Volatility (`0.00e+00`).
- **Manual Gradient Descent vs Closed-Form OLS:** Trained 3,500 epochs on real AAPL training features (`lr=0.02`); converged within max weight difference `1.16e-07` and bias difference `2.17e-18`.

## 5. Classical ML vs. PyTorch Deep Learning Benchmark (Sections 8–9)
All 9 models were evaluated on the exact same `3,610` aligned held-out test forecasts (`361` unseen trading days x `10` equities, `2025-06-30` to `2026-12-03`).

| Family | Model | RMSE ($) | MAE ($) | MAPE (%) | R² | Dir. Acc. (%) | Return MAE (bps) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Naive Random Walk | 7.1756 | 3.8739 | 1.2391 | 0.99840 | 49.86 | 124.02 |
| Classical ML | Linear / Ridge Regression | 7.1883 | 3.8878 | 1.2437 | 0.99839 | 50.19 | 124.39 |
| Classical ML | Random Forest | 7.2051 | 3.8938 | 1.2457 | 0.99838 | 51.58 | 124.53 |
| Classical ML | XGBoost | 7.1840 | 3.8742 | 1.2391 | 0.99839 | 52.19 | 123.93 |
| Classical ML | SVR (RBF Kernel) | 7.2189 | 3.9010 | 1.2486 | 0.99838 | 50.58 | 124.83 |
| Deep Learning (PyTorch) | LSTM | 7.1635 | 3.8664 | 1.2380 | 0.99840 | 52.13 | 123.82 |
| Deep Learning (PyTorch) | GRU | 7.1910 | 3.8767 | 1.2411 | 0.99839 | 52.08 | 124.06 |
| Deep Learning (PyTorch) | Bidirectional LSTM | 7.1835 | 3.8757 | 1.2403 | 0.99839 | 52.08 | 124.02 |
| Deep Learning (PyTorch) | Transformer | 7.1733 | 3.8710 | 1.2390 | 0.99840 | 52.08 | 123.90 |

- **Why LSTM & Transformer Won Here:** Predicting stationary daily log returns under Huber loss (with MinMax-scaled 60-day sliding windows and early stopping) allowed **LSTM** (`$3.8664` MAE, `52.13%` DirAcc) and **Transformer** (`$3.8710` MAE, `52.08%` DirAcc) to capture multi-week volatility/momentum regimes better than static tree splits. On the classical side, **XGBoost** achieved the highest directional accuracy (`52.19%`) and strong 5-day horizon accuracy (`56.80%` vs `50.02%` naive).

## 6. Financial News Sentiment Analysis & Ablation (Section 10)
- **Corpus & Look-Ahead Guard:** Scored `1,458` unique real headlines using both `ProsusAI/finbert` and `VADER` (`r = 0.3765`). Exactly `64` headlines published after 16:00 US/Eastern were shifted strictly to the next trading session.
- **Honest Ablation Result:** Without Sentiment MAE = `$3.8778` (`51.50%` DirAcc) vs With Sentiment MAE = `$3.8780` (`51.41%` DirAcc). Adding sparse public RSS sentiment features did not measurably reduce overall test MAE vs pure price/macro features (because historical RSS archives cover primarily 2025-2026 rather than the 2015-2023 training split). Sentiment remains valuable as an independent qualitative overlay in the Recommendation Engine (Section 12).

## 7. Portfolio Optimization & Out-of-Sample Backtest (Section 11)
- **Strictly Pre-Test Parameter Estimation (`2015-01-05` to `2025-06-27`):** Fitted Ledoit-Wolf shrinkage covariance (`shrinkage = 0.0104`) and Jorion (1986) Bayes-Stein mean shrinkage (`phi = 0.650`) with a `<=25%` single-asset cap. Cross-checked against `20,000` Monte Carlo portfolios.

| Strategy (361 Unseen Days: Jun 2025 – Dec 2026) | Cum Return (%) | Ann Return (%) | Ann Vol (%) | Sharpe | Sortino | Max DD (%) | Beta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Min-Variance (Ledoit-Wolf) | 41.47 | 25.00 | 12.47 | 1.6840 | 2.7310 | -8.23 | 0.0255 |
| Max-Sharpe (Bayes-Stein + L2) | 30.57 | 19.45 | 12.91 | 1.1972 | 1.8839 | -11.98 | 0.7482 |
| Max-Sharpe (Unregularized Hist) | 17.60 | 12.83 | 17.50 | 0.5048 | 0.7855 | -17.85 | 1.0625 |
| Equal-Weight Baseline | 35.41 | 21.78 | 11.10 | 1.6027 | 2.4670 | -9.24 | 0.6250 |
| S&P 500 Benchmark (^GSPC) | 19.97 | 13.68 | 13.93 | 0.6953 | 0.9833 | -11.62 | 1.0000 |

- **Honest Failure Analysis (Mean-Estimation Error):** Unregularized historical Max-Sharpe over-concentrated in past winner NVDA/JPM (OOS Sharpe=0.5048), whereas Bayes-Stein+L2 lifted OOS Sharpe to 1.1972 and Ledoit-Wolf Min-Variance achieved 1.6840 (beating Equal-Weight 1.6027 and S&P 500).

## 8. AI Recommendation Engine & Rebalancing (Section 12)
- **Signal Fusion (`as of 2026-12-03`):** `Composite = 0.50*Forecast + 0.25*Sentiment - 0.25*Risk` with symmetric `+/-0.15` no-trade band produces **2 BUY** (`NVDA`, `MSFT`), **6 HOLD**, and **2 SELL** (`CAT`, `XOM`).
- **OOS Hit-Rate Backtest:** BUY calls achieved `51.87%` hit-rate (`1016` calls) vs `52.08%` Buy-and-Hold positive days; signal-tilted portfolio returned `+38.02%` (Sharpe `1.406`) vs Equal-Weight Buy-and-Hold `+33.62%` (Sharpe `1.514`).

## 9. Limitations, Honest Failure Analysis & Section 17 Future Roadmap
- **Low Signal-to-Noise in Daily Returns:** Even leakage-free winning models beat Random Walk by narrow daily margins (`~2.27%` directional edge), reflecting near-efficient large-cap US markets.
- **Public RSS Sentiment Sparsity:** Free news feeds cover recent years rather than deep 10-year tick-aligned historical archives, limiting supervised training lift.
- **Static Backtest Friction:** Current backtest omits brokerage commissions, bid-ask slippage, and dynamic monthly rebalancing costs.
- **Future Enhancements (PRD Section 17):** Quantile/DeepAR probabilistic intervals, Temporal Fusion Transformer (multivariate cross-asset attention), Black-Litterman equilibrium blending, CVaR/Risk-Parity optimization, transaction-cost modelling, MLflow registry, and Dockerised daily CI pipelines.
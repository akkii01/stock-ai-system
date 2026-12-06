# Northgate AI Stock Market Prediction & Portfolio Optimization System

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-ee4c2c)
![FinBERT](https://img.shields.io/badge/NLP-FinBERT_Sentiment-f59e0b)
![Streamlit](https://img.shields.io/badge/Dashboard-7_Panel_Streamlit-ff4b4b)
![Pytest](https://img.shields.io/badge/Pytest-5_of_5_Passed-10b981)

**Repository:** https://github.com/akkii01/stock-ai-system  
**Author:** Akshit Raj  
**Commissioning Brief:** Northgate Quantitative Research (NQR) — Applied AI Capstone (PRD v1.0)

> **Disclaimer:** This platform is an educational quantitative research and decision-support system. None of its price forecasts, sentiment scores, portfolio allocations, or BUY/HOLD/SELL signals constitute financial or investment advice.

---

## Executive Summary

An end-to-end, strictly leak-free quantitative equity forecasting and portfolio optimization system covering **10 liquid US large-cap equities** (`AAPL, MSFT, JPM, XOM, JNJ, PG, NVDA, KO, CAT, HD`), the **S&P 500 benchmark (`^GSPC`)**, **CBOE VIX (`^VIX`)**, and **4 FRED macroeconomic indicators** (`DGS10, DGS3MO, CPIAUCSL, UNRATE`) across **12 years** (`2015-01-02` to `2026-12-04`, `2,999` trading sessions).

### Official PRD Acceptance Criteria Status

| Acceptance Bar (PRD Sec 1 & 14) | Out-of-Sample Result (`3,610` Aligned Test Forecasts / `361` Days) | Status |
| :--- | :--- | :---: |
| **Forecasting:** Beat Naive Random Walk on MAE & Directional Accuracy | **PyTorch LSTM:** `$3.8664` MAE vs `$3.8739` Naive; **52.13%** Dir. Acc. vs **49.86%** (+2.27%) | **PASS** |
| **Sentiment:** Measure & honestly report with-vs-without impact | FinBERT + VADER on `1,458` headlines (`r = 0.3765`); Delta MAE `+0.00020 USD` (honestly reported) | **PASS** |
| **Portfolio:** Optimized MPT Sharpe > Equal-Weight Baseline (OOS) | **Ledoit-Wolf Min-Variance:** `1.6840` Sharpe (`+41.47%`, `-8.23%` DD) vs Equal-Wt `1.6027` & S&P 500 `0.6953` | **PASS** |
| **Engineering & Math:** Scratch math, 1-command rebuild & 7-panel UI | Manual GD vs OLS diff `1.16e-07`, `run_pipeline.py`, `13-page PDF report`, `5/5 pytest` passing | **PASS** |

---

## Headline Results (Strictly Leak-Free Held-Out Test Window)

### 1. Classical ML vs. PyTorch Deep Learning Benchmark (3,610 Test Forecasts)

All 9 models predicted stationary next-day Adjusted Close log returns and were inverted back to price space on identical aligned splits (`Train: 2015–2023`, `Val: 2023–2025`, `Test: 2025–2026`, zero target-date overlap):

| Family | Model | Test RMSE ($) | Test MAE ($) | Test MAPE (%) | Test R² | Dir. Acc. (%) | Return MAE (bps) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Naive Random Walk | 7.1756 | 3.8739 | 1.2391 | 0.99840 | 49.86 | 124.02 |
| Classical ML | Linear / Ridge Regression | 7.1883 | 3.8878 | 1.2437 | 0.99839 | 50.19 | 124.39 |
| Classical ML | Random Forest | 7.2051 | 3.8938 | 1.2457 | 0.99838 | 51.58 | 124.53 |
| Classical ML | **XGBoost** | 7.1840 | 3.8742 | 1.2391 | 0.99839 | **52.19** | 123.93 |
| Classical ML | SVR (RBF Kernel) | 7.2189 | 3.9010 | 1.2486 | 0.99838 | 50.58 | 124.83 |
| Deep Learning (PyTorch) | **LSTM (Winner)** | **7.1635** | **3.8664** | **1.2380** | **0.99840** | **52.13** | **123.82** |
| Deep Learning (PyTorch) | GRU | 7.1910 | 3.8767 | 1.2411 | 0.99839 | 52.08 | 124.06 |
| Deep Learning (PyTorch) | Bidirectional LSTM | 7.1835 | 3.8757 | 1.2403 | 0.99839 | 52.08 | 124.02 |
| Deep Learning (PyTorch) | **Transformer** | **7.1733** | **3.8710** | **1.2390** | **0.99840** | **52.08** | **123.90** |

*5-Day Forward Horizon Check (PRD Sec 2.1): XGBoost 5-day directional accuracy reached **56.80%** vs **50.02%** Naive persistence.*

### 2. Out-of-Sample Portfolio Optimization Backtest (361 Unseen Sessions: Jun 2025 – Dec 2026)

Weights were estimated strictly on pre-test in-sample returns (`2015-01-05` to `2025-06-27`) using Ledoit-Wolf covariance shrinkage, Jorion (1986) Bayes-Stein mean shrinkage, L2 weight regularisation, and a 25% single-asset cap, cross-checked against 20,000 Monte Carlo portfolios:

| Strategy | Cum. Return (%) | Ann. Return (%) | Ann. Vol (%) | Sharpe | Sortino | Max DD (%) | Beta (^GSPC) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Min-Variance (Ledoit-Wolf)** | **41.47** | **25.00** | 12.47 | **1.6840** | **2.7310** | **-8.23** | 0.0255 |
| **Max-Sharpe (Bayes-Stein + L2)** | 30.57 | 19.45 | 12.91 | 1.1972 | 1.8839 | -11.98 | 0.7482 |
| Max-Sharpe (Unregularized Hist) | 17.60 | 12.83 | 17.50 | 0.5048 | 0.7855 | -17.85 | 1.0625 |
| Equal-Weight Baseline (1/N) | 35.41 | 21.78 | 11.10 | 1.6027 | 2.4670 | -9.24 | 0.6250 |
| S&P 500 Benchmark (`^GSPC`) | 19.97 | 13.68 | 13.93 | 0.6953 | 0.9833 | -11.62 | 1.0000 |

---

## Repository Structure

```text
stock-ai-system/
├── data/
│   ├── raw/                        # Raw Yahoo Finance & FRED downloads (ignored in git)
│   └── processed/                  # Cleaned panel, features & sentiment (ignored in git)
├── src/
│   ├── ingest.py                   # Sec 3: Sequential yfinance + FRED CSV ingestion
│   ├── clean.py                    # Sec 4: Calendar alignment, ffill-only, OHLC invariants
│   ├── features.py                 # Sec 5: 54 leak-free features + split-internal L=60 windows
│   ├── eda.py                      # Sec 6: ADF, correlations, VIX, STL, QQ-plot + 01_eda.ipynb
│   ├── math_utils.py               # Sec 7: From-scratch returns, cov, Beta, Sharpe, VaR & NumPy GD
│   ├── models_ml.py                # Sec 8: Naive RW + Ridge, RF, XGBoost, RBF SVR (TimeSeriesSplit)
│   ├── models_dl.py                # Sec 9: PyTorch LSTM, GRU, BiLSTM, Transformer (Huber + ES)
│   ├── sentiment.py                # Sec 10: ProsusAI/FinBERT + VADER + 16:00 ET look-ahead guard
│   ├── portfolio.py                # Sec 11: Ledoit-Wolf + Bayes-Stein MPT + 20k Monte Carlo
│   ├── recommend.py                # Sec 12: Transparent BUY/HOLD/SELL fusion & 5% rebalancing
│   ├── build_report.py             # Sec 14: 13-page written technical report (.md + .pdf)
│   └── utils.py                    # Logging, YAML config loader & deterministic seeding
├── models/                         # Saved ML/DL artifacts, scoreboards & JSON audit summaries
├── notebooks/
│   └── 01_eda.ipynb                # Decision-linked Exploratory Data Analysis notebook
├── dashboard/
│   └── app.py                      # Sec 13: 7-Panel Dark Glassmorphic Streamlit Command Center
├── reports/
│   ├── data_quality.md             # Cleaning & OHLC invariant audit report
│   ├── Northgate_Final_Report.md   # Full technical report (Markdown)
│   ├── Northgate_Final_Report.pdf  # 13-page print-ready PDF report with 11 embedded figures
│   └── figures/                    # 11 publication-quality EDA, ML/DL & Portfolio PNG charts
├── tests/
│   └── test_pipeline.py            # Automated pytest suite (5/5 passed)
├── run_pipeline.py                 # One-command full pipeline reproduction
├── config.yaml                     # Universe, dates, split ratios, hyperparameters & seed
├── requirements.txt                # Pinned Python dependencies
└── README.md
```

Quickstart & One-Command Reproduction
1. Clone & Set Up Environment
```
git clone https://github.com/akkii01/stock-ai-system.git
cd stock-ai-system
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```
(On macOS/Linux, activate using source venv/bin/activate.)

2. Full End-to-End Pipeline Rebuild (One Command)
```
python run_pipeline.py
```
(Optional fast flags: --skip-ingest to reuse local raw data, --skip-dl to reuse saved PyTorch weights, --skip-sentiment to reuse cached FinBERT scores.)

3. Launch 7-Panel Interactive Streamlit Dashboard
```
streamlit run dashboard/app.py
```
Once the local server starts, open your browser and visit:
```
http://localhost:8501
```

4. Run Automated Verification Tests
```
pytest tests/test_pipeline.py -v
```

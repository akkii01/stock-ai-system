"""Automated Pytest Verification Suite for Northgate AI Stock Predictor & Portfolio System."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.math_utils import (
    covariance_matrix_scratch,
    gd_linreg,
    log_returns,
    simple_returns,
)
from src.sentiment import map_timestamp_to_session
from src.utils import load_config


@pytest.fixture(scope="module")
def config():
    return load_config(str(ROOT / "config.yaml"))


def test_cleaned_panel_integrity(config):
    """PRD Sec 3.4 & 4: Zero missing prices, >=8 years history, 10 tickers, OHLC invariants."""
    df = pd.read_parquet(ROOT / config["paths"]["cleaned_panel"])
    assert df["ticker"].nunique() == 10
    assert df["date"].nunique() >= 2000, "History must be >= 8 years (~2000 trading days)"
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        assert df[col].isna().sum() == 0, f"Nulls found in {col}"
    assert (df["Adj Close"] > 0).all()
    assert (df["Low"] <= df[["Open", "Close", "High"]].min(axis=1) + 1e-4).all()
    assert (df["High"] >= df[["Open", "Close", "Low"]].max(axis=1) - 1e-4).all()


def test_feature_store_zero_leakage_splits(config):
    """PRD Sec 5 & 8.2: Strictly chronological 70/15/15 splits with zero target-date overlap."""
    df = pd.read_parquet(ROOT / config["paths"]["features_panel"])
    with open(ROOT / config["paths"]["feature_meta"], "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert df[meta["feature_columns"]].isna().sum().sum() == 0
    max_tr_target = pd.to_datetime(df.loc[df["split"] == "train", "target_date"]).max()
    min_va_date = pd.to_datetime(df.loc[df["split"] == "val", "date"]).min()
    max_va_target = pd.to_datetime(df.loc[df["split"] == "val", "target_date"]).max()
    min_te_date = pd.to_datetime(df.loc[df["split"] == "test", "date"]).min()

    assert max_tr_target < min_va_date, "Train target_date leaked into validation split!"
    assert max_va_target < min_te_date, "Validation target_date leaked into test split!"


def test_from_scratch_math_and_manual_gd():
    """PRD Sec 7: Verify from-scratch returns, covariance, and manual GD match analytical OLS."""
    rng = np.random.default_rng(42)
    prices = np.array([100.0, 105.0, 102.9, 108.045])
    assert np.allclose(simple_returns(prices), np.array([0.05, -0.02, 0.05]), atol=1e-10)
    assert np.allclose(log_returns(prices), np.log(prices[1:] / prices[:-1]), atol=1e-12)

    mat = rng.normal(0.0, 0.02, size=(250, 4))
    assert np.allclose(covariance_matrix_scratch(mat), np.cov(mat, rowvar=False, ddof=1), atol=1e-12)

    X = rng.normal(0, 1, size=(400, 3))
    w_true = np.array([2.5, -1.5, 0.8])
    b_true = 1.2
    y = X @ w_true + b_true
    w_gd, b_gd, losses = gd_linreg(X, y, lr=0.05, epochs=1000)
    assert losses[-1] < 1e-10
    assert np.allclose(w_gd, w_true, atol=1e-4)
    assert abs(b_gd - b_true) < 1e-4


def test_sentiment_after_close_lookahead_guard():
    """PRD Sec 10.3: News at 18:00 ET on day t must map strictly to trading session t+1."""
    trading_days = np.array(["2026-05-04", "2026-05-05", "2026-05-06"], dtype="datetime64[D]")
    # 18:00 EDT = 22:00 UTC on 2026-05-04 -> must map to 2026-05-05
    ts_after_close = pd.Timestamp("2026-05-04 22:00:00+00:00")
    # 11:00 EDT = 15:00 UTC on 2026-05-04 -> maps to same session 2026-05-04
    ts_intraday = pd.Timestamp("2026-05-04 15:00:00+00:00")

    assert map_timestamp_to_session(ts_after_close, trading_days) == pd.Timestamp("2026-05-05")
    assert map_timestamp_to_session(ts_intraday, trading_days) == pd.Timestamp("2026-05-04")


def test_prd_acceptance_bars_and_deliverables(config):
    """PRD Sec 1, 14 & 19: Verify both official acceptance bars and all required artefacts."""
    models_dir = ROOT / config["paths"]["models_dir"]
    with open(models_dir / "forecasting_summary.json", "r", encoding="utf-8") as f:
        fc = json.load(f)
    with open(models_dir / "portfolio_summary.json", "r", encoding="utf-8") as f:
        pf = json.load(f)

    # Bar 1: Best forecaster beats Naive Random Walk on both MAE and Directional Accuracy
    assert fc["beats_naive_mae"] is True, "Best model did not beat Naive Random Walk MAE!"
    assert fc["beats_naive_dir_acc"] is True, "Best model did not beat Naive Random Walk DirAcc!"

    # Bar 2: Optimized MPT portfolio beats Equal-Weight Baseline on out-of-sample Sharpe
    assert pf["beats_equal_weight_sharpe_oos"] is True, "Optimized MPT Sharpe did not beat Equal-Weight!"

    # All 9 models present in headline benchmark
    bench = pd.read_csv(models_dir / "all_models_benchmark.csv")
    assert len(bench) == 9, f"Expected 9 rows in benchmark table, found {len(bench)}"

    # Core required deliverables exist on disk
    required = [
        ROOT / "reports" / "data_quality.md",
        ROOT / "reports" / "Northgate_Final_Report.md",
        ROOT / "reports" / "Northgate_Final_Report.pdf",
        ROOT / "notebooks" / "01_eda.ipynb",
        ROOT / "dashboard" / "app.py",
        models_dir / "ml_xgboost.joblib",
        models_dir / "dl_lstm.pt",
        models_dir / "dl_gru.pt",
        models_dir / "dl_bilstm.pt",
        models_dir / "dl_transformer.pt",
        models_dir / "recommendations_table.csv",
        models_dir / "rebalancing_plan.csv",
    ]
    for path in required:
        assert path.exists(), f"Missing required deliverable: {path}"
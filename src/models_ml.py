"""PRD Section 8: Classical ML Regressors (TimeSeriesSplit CV) & Naive Random Walk Baseline."""
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import ensure_parent_dir, load_config, set_global_seed, setup_logger

logger = setup_logger("ModelsML")


def compute_forecast_metrics(
    p_curr: np.ndarray,
    p_true: np.ndarray,
    r_true: np.ndarray,
    r_pred: np.ndarray,
    dir_pred_override: np.ndarray = None,
) -> Dict[str, float]:
    """Invert predicted log returns to Adjusted Close price space and compute all 5 PRD metrics."""
    p_curr = np.asarray(p_curr, dtype=np.float64)
    p_true = np.asarray(p_true, dtype=np.float64)
    r_true = np.asarray(r_true, dtype=np.float64)
    r_pred = np.asarray(r_pred, dtype=np.float64)

    p_pred = p_curr * np.exp(np.clip(r_pred, -0.25, 0.25))
    rmse = float(np.sqrt(mean_squared_error(p_true, p_pred)))
    mae = float(mean_absolute_error(p_true, p_pred))
    mape = float(np.mean(np.abs((p_true - p_pred) / np.maximum(p_true, 1e-8))) * 100.0)
    r2 = float(r2_score(p_true, p_pred))

    if dir_pred_override is not None:
        dir_acc = float(np.mean((dir_pred_override > 0) == (r_true > 0)) * 100.0)
    else:
        dir_acc = float(np.mean((r_pred > 0) == (r_true > 0)) * 100.0)

    ret_mae = float(mean_absolute_error(r_true, r_pred))
    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE": round(mape, 4),
        "R2": round(r2, 5),
        "Dir_Acc_Pct": round(dir_acc, 2),
        "Return_MAE_bps": round(ret_mae * 10000.0, 2),
    }


def _add_ticker_dummies(df: pd.DataFrame, tickers: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Build deterministic one-hot ticker indicator matrix so pooled models know stock identity."""
    cols = [f"is_{t}" for t in tickers]
    mat = np.zeros((len(df), len(tickers)), dtype=np.float64)
    t_series = df["ticker"].values
    for idx, t in enumerate(tickers):
        mat[:, idx] = (t_series == t).astype(np.float64)
    return mat, cols


def _align_eval_subset(df: pd.DataFrame, seq_len: int) -> pd.DataFrame:
    """Slice exact same post-warmup rows per ticker as DL sequence models (L=60 inside split)."""
    parts = []
    for _, grp in df.groupby("ticker", sort=True):
        g = grp.sort_values("date").reset_index(drop=True)
        parts.append(g.iloc[seq_len - 1 :])
    return pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


def _tune_with_tscv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    candidates: List[Tuple[str, object, bool]],
    n_splits: int = 5,
) -> Tuple[str, object, bool, List[Dict]]:
    """PRD Listing 8.1: Expanding-window TimeSeriesSplit CV with scaler fit strictly inside each fold."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_mae = float("inf")
    best_entry = None
    cv_logs = []

    for label, model_factory, needs_scale in candidates:
        fold_maes = []
        fold_dirs = []
        for tr_idx, va_idx in tscv.split(X_train):
            Xtr, Xva = X_train[tr_idx], X_train[va_idx]
            ytr, yva = y_train[tr_idx], y_train[va_idx]

            if needs_scale:
                sc = StandardScaler().fit(Xtr)
                Xtr_in, Xva_in = sc.transform(Xtr), sc.transform(Xva)
            else:
                Xtr_in, Xva_in = Xtr, Xva

            m = model_factory()
            m.fit(Xtr_in, ytr)
            preds = m.predict(Xva_in)
            fold_maes.append(float(mean_absolute_error(yva, preds)))
            fold_dirs.append(float(np.mean((preds > 0) == (yva > 0)) * 100.0))

        mean_mae = float(np.mean(fold_maes))
        mean_dir = float(np.mean(fold_dirs))
        cv_logs.append(
            {
                "config": label,
                "cv_return_mae_bps": round(mean_mae * 10000.0, 3),
                "cv_dir_acc_pct": round(mean_dir, 2),
            }
        )
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_entry = (label, model_factory, needs_scale)

    return best_entry[0], best_entry[1], best_entry[2], cv_logs


def _train_per_ticker_svr(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_eval_df: pd.DataFrame,
    feature_cols: List[str],
    n_splits: int = 5,
) -> Tuple[Dict[str, Dict], np.ndarray, np.ndarray, List[Dict]]:
    """Train exact RBF-kernel SVR per ticker with TimeSeriesSplit CV (fast, exact kernel, zero leakage)."""
    svr_grid = [
        {"C": 0.2, "epsilon": 0.2, "gamma": "scale"},
        {"C": 0.5, "epsilon": 0.1, "gamma": "scale"},
        {"C": 1.0, "epsilon": 0.1, "gamma": "auto"},
    ]
    tscv = TimeSeriesSplit(n_splits=n_splits)

    val_preds = np.zeros(len(val_df), dtype=np.float64)
    test_preds = np.zeros(len(test_eval_df), dtype=np.float64)
    svr_artifacts = {}
    cv_summary = []

    for ticker in sorted(train_df["ticker"].unique()):
        tr_sub = train_df[train_df["ticker"] == ticker].sort_values("date")
        va_mask = (val_df["ticker"] == ticker).values
        te_mask = (test_eval_df["ticker"] == ticker).values

        X_tr = tr_sub[feature_cols].to_numpy(dtype=np.float64)
        y_tr = tr_sub["target_log_ret_1d"].to_numpy(dtype=np.float64)

        best_cfg = svr_grid[0]
        best_mae = float("inf")

        for cfg in svr_grid:
            f_maes = []
            for f_tr, f_va in tscv.split(X_tr):
                xsc = StandardScaler().fit(X_tr[f_tr])
                ysc = StandardScaler().fit(y_tr[f_tr].reshape(-1, 1))
                svr = SVR(kernel="rbf", C=cfg["C"], epsilon=cfg["epsilon"], gamma=cfg["gamma"])
                svr.fit(xsc.transform(X_tr[f_tr]), ysc.transform(y_tr[f_tr].reshape(-1, 1)).ravel())
                p_sc = svr.predict(xsc.transform(X_tr[f_va])).reshape(-1, 1)
                p_ret = ysc.inverse_transform(p_sc).ravel()
                f_maes.append(float(mean_absolute_error(y_tr[f_va], p_ret)))
            m_mae = float(np.mean(f_maes))
            if m_mae < best_mae:
                best_mae = m_mae
                best_cfg = cfg

        # Fit final per-ticker SVR strictly on full train split
        x_scaler = StandardScaler().fit(X_tr)
        y_scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
        final_svr = SVR(
            kernel="rbf",
            C=best_cfg["C"],
            epsilon=best_cfg["epsilon"],
            gamma=best_cfg["gamma"],
        )
        final_svr.fit(x_scaler.transform(X_tr), y_scaler.transform(y_tr.reshape(-1, 1)).ravel())

        X_va = val_df.loc[va_mask, feature_cols].to_numpy(dtype=np.float64)
        X_te = test_eval_df.loc[te_mask, feature_cols].to_numpy(dtype=np.float64)

        val_preds[va_mask] = y_scaler.inverse_transform(
            final_svr.predict(x_scaler.transform(X_va)).reshape(-1, 1)
        ).ravel()
        test_preds[te_mask] = y_scaler.inverse_transform(
            final_svr.predict(x_scaler.transform(X_te)).reshape(-1, 1)
        ).ravel()

        svr_artifacts[ticker] = {
            "model": final_svr,
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "best_params": best_cfg,
        }
        cv_summary.append(
            {"ticker": ticker, "best_params": best_cfg, "cv_return_mae_bps": round(best_mae * 10000.0, 2)}
        )

    return svr_artifacts, val_preds, test_preds, cv_summary


def _train_multiday_horizon5_model(
    panel: pd.DataFrame, feature_cols: List[str], tickers: List[str], seed: int
) -> Tuple[XGBRegressor, Dict]:
    """PRD Section 2.1: Direct 5-day forward closing price regressor alongside next-day (h=1)."""
    parts = []
    for _, grp in panel.groupby("ticker", sort=True):
        g = grp.sort_values("date").copy()
        g["target_adj_close_5d"] = g["Adj Close"].shift(-5)
        g["target_log_ret_5d"] = np.log(g["target_adj_close_5d"] / g["Adj Close"])
        # Purge last 5 rows of train/val so 5-day target never crosses split boundary
        for sp in ("train", "val"):
            sp_idx = g.index[g["split"] == sp]
            if len(sp_idx) > 5:
                g.loc[sp_idx[-5:], "target_log_ret_5d"] = np.nan
        parts.append(g)

    df5 = pd.concat(parts, ignore_index=True).dropna(subset=["target_log_ret_5d", "target_adj_close_5d"])
    tr5 = df5[df5["split"] == "train"].sort_values(["date", "ticker"]).reset_index(drop=True)
    va5 = df5[df5["split"] == "val"].sort_values(["date", "ticker"]).reset_index(drop=True)
    te5 = df5[df5["split"] == "test"].sort_values(["date", "ticker"]).reset_index(drop=True)

    Xtr = np.hstack([tr5[feature_cols].to_numpy(dtype=np.float64), _add_ticker_dummies(tr5, tickers)[0]])
    Xva = np.hstack([va5[feature_cols].to_numpy(dtype=np.float64), _add_ticker_dummies(va5, tickers)[0]])
    Xte = np.hstack([te5[feature_cols].to_numpy(dtype=np.float64), _add_ticker_dummies(te5, tickers)[0]])

    model5 = XGBRegressor(
        n_estimators=250,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=10.0,
        reg_alpha=1.0,
        tree_method="hist",
        early_stopping_rounds=20,
        n_jobs=-1,
        random_state=seed,
    )
    model5.fit(
        Xtr,
        tr5["target_log_ret_5d"].to_numpy(dtype=np.float64),
        eval_set=[(Xva, va5["target_log_ret_5d"].to_numpy(dtype=np.float64))],
        verbose=False,
    )
    pred_r5 = model5.predict(Xte)
    naive_m5 = compute_forecast_metrics(
        te5["Adj Close"].values,
        te5["target_adj_close_5d"].values,
        te5["target_log_ret_5d"].values,
        np.zeros(len(te5)),
        dir_pred_override=te5["ret5"].values,
    )
    xgb_m5 = compute_forecast_metrics(
        te5["Adj Close"].values,
        te5["target_adj_close_5d"].values,
        te5["target_log_ret_5d"].values,
        pred_r5,
    )
    return model5, {"horizon_days": 5, "naive_random_walk_5d": naive_m5, "xgboost_5d": xgb_m5}


def train_classical_ml(config_path: str = "config.yaml") -> pd.DataFrame:
    """Train & benchmark Naive Random Walk + 4 Classical ML regressors on leak-free splits."""
    t0 = time.time()
    config = load_config(config_path)
    seed = config["project"]["random_seed"]
    set_global_seed(seed)

    feat_path = Path(config["paths"]["features_panel"])
    meta_path = Path(config["paths"]["feature_meta"])
    models_dir = Path(config["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(feat_path)
    panel["date"] = pd.to_datetime(panel["date"])
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols: List[str] = meta["feature_columns"]
    tickers: List[str] = meta["tickers"]
    seq_len: int = config["features"]["sequence_length"]
    n_cv_splits: int = config["splitting"]["ts_cv_splits"]

    # Sort chronologically by (date, ticker) so TimeSeriesSplit respects exact time ordering
    train_df = panel[panel["split"] == "train"].sort_values(["date", "ticker"]).reset_index(drop=True)
    val_df = panel[panel["split"] == "val"].sort_values(["date", "ticker"]).reset_index(drop=True)
    test_full_df = panel[panel["split"] == "test"].sort_values(["date", "ticker"]).reset_index(drop=True)

    # Align held-out test evaluation window with DL L=60 sequences (identical 3,610 test rows!)
    test_eval_df = _align_eval_subset(test_full_df, seq_len=seq_len)
    val_eval_df = _align_eval_subset(val_df, seq_len=seq_len)

    logger.info(
        f"Training splits -> Train: {len(train_df):,} rows | Val: {len(val_df):,} rows "
        f"(aligned {len(val_eval_df):,}) | Held-Out Test (L={seq_len} aligned): {len(test_eval_df):,} rows"
    )

    # Build pooled feature matrices (54 features + 10 ticker one-hot indicators = 64 features)
    dum_tr, dummy_cols = _add_ticker_dummies(train_df, tickers)
    dum_va, _ = _add_ticker_dummies(val_eval_df, tickers)
    dum_te, _ = _add_ticker_dummies(test_eval_df, tickers)
    pooled_cols = feature_cols + dummy_cols

    X_tr = np.hstack([train_df[feature_cols].to_numpy(dtype=np.float64), dum_tr])
    y_tr = train_df["target_log_ret_1d"].to_numpy(dtype=np.float64)

    X_va = np.hstack([val_eval_df[feature_cols].to_numpy(dtype=np.float64), dum_va])
    y_va = val_eval_df["target_log_ret_1d"].to_numpy(dtype=np.float64)

    X_te = np.hstack([test_eval_df[feature_cols].to_numpy(dtype=np.float64), dum_te])
    y_te = test_eval_df["target_log_ret_1d"].to_numpy(dtype=np.float64)

    # Fit pooled StandardScaler strictly on train split ONLY (PRD Section 5.4)
    scaler_pooled = StandardScaler().fit(X_tr)
    X_tr_sc = scaler_pooled.transform(X_tr)
    X_va_sc = scaler_pooled.transform(X_va)
    X_te_sc = scaler_pooled.transform(X_te)
    joblib.dump(scaler_pooled, models_dir / "ml_feature_scaler.joblib")

    p_curr_te = test_eval_df["Adj Close"].to_numpy(dtype=np.float64)
    p_true_te = test_eval_df["target_adj_close"].to_numpy(dtype=np.float64)
    p_curr_va = val_eval_df["Adj Close"].to_numpy(dtype=np.float64)
    p_true_va = val_eval_df["target_adj_close"].to_numpy(dtype=np.float64)

    scoreboard: List[Dict] = []
    cv_report: Dict = {}
    val_pred_map: Dict[str, np.ndarray] = {}
    test_pred_map: Dict[str, np.ndarray] = {}
    q90_rel_err_map: Dict[str, float] = {}

    # -------------------------------------------------------------------------
    # 0. Naive Random Walk Baseline (tomorrow = today; persistence for direction)
    # -------------------------------------------------------------------------
    naive_r_te = np.zeros_like(y_te)
    naive_m = compute_forecast_metrics(
        p_curr_te, p_true_te, y_te, naive_r_te, dir_pred_override=test_eval_df["ret1"].values
    )
    scoreboard.append({"Family": "Baseline", "Model": "Naive Random Walk", **naive_m})
    test_pred_map["naive_rw"] = naive_r_te

    # -------------------------------------------------------------------------
    # 1. Linear / Ridge Regression (TimeSeriesSplit CV over alpha)
    # -------------------------------------------------------------------------
    logger.info("[1/4] Tuning Linear / Ridge Regression via 5-fold TimeSeriesSplit...")
    ridge_candidates = [
        (f"Ridge(alpha={a})", (lambda alpha=a: Ridge(alpha=alpha, random_state=seed)), True)
        for a in (10.0, 100.0, 1000.0, 5000.0, 20000.0)
    ]
    best_r_lbl, best_r_factory, _, r_cv = _tune_with_tscv(X_tr, y_tr, ridge_candidates, n_splits=n_cv_splits)
    ridge_model = best_r_factory()
    ridge_model.fit(X_tr_sc, y_tr)
    va_pred_ridge = ridge_model.predict(X_va_sc)
    te_pred_ridge = ridge_model.predict(X_te_sc)
    ridge_m = compute_forecast_metrics(p_curr_te, p_true_te, y_te, te_pred_ridge)
    scoreboard.append({"Family": "Classical ML", "Model": "Linear / Ridge Regression", **ridge_m})
    val_pred_map["ridge"] = va_pred_ridge
    test_pred_map["ridge"] = te_pred_ridge
    cv_report["ridge"] = {"selected": best_r_lbl, "folds": r_cv}
    joblib.dump(ridge_model, models_dir / "ml_ridge.joblib")
    logger.info(f"  -> {best_r_lbl} | Test MAE=${ridge_m['MAE']:.3f} | DirAcc={ridge_m['Dir_Acc_Pct']:.2f}%")

    # -------------------------------------------------------------------------
    # 2. Random Forest Regressor (TimeSeriesSplit CV)
    # -------------------------------------------------------------------------
    logger.info("[2/4] Tuning Random Forest Regressor via 5-fold TimeSeriesSplit...")
    rf_candidates = [
        (
            "RF(depth=4,leaf=40)",
            lambda: RandomForestRegressor(
                n_estimators=120, max_depth=4, min_samples_leaf=40, max_samples=0.6, n_jobs=-1, random_state=seed
            ),
            False,
        ),
        (
            "RF(depth=6,leaf=30)",
            lambda: RandomForestRegressor(
                n_estimators=120, max_depth=6, min_samples_leaf=30, max_samples=0.6, n_jobs=-1, random_state=seed
            ),
            False,
        ),
        (
            "RF(depth=8,leaf=20)",
            lambda: RandomForestRegressor(
                n_estimators=120, max_depth=8, min_samples_leaf=20, max_samples=0.6, n_jobs=-1, random_state=seed
            ),
            False,
        ),
    ]
    best_rf_lbl, best_rf_factory, _, rf_cv = _tune_with_tscv(X_tr, y_tr, rf_candidates, n_splits=n_cv_splits)
    rf_model = best_rf_factory()
    rf_model.fit(X_tr, y_tr)
    va_pred_rf = rf_model.predict(X_va)
    te_pred_rf = rf_model.predict(X_te)
    rf_m = compute_forecast_metrics(p_curr_te, p_true_te, y_te, te_pred_rf)
    scoreboard.append({"Family": "Classical ML", "Model": "Random Forest", **rf_m})
    val_pred_map["rf"] = va_pred_rf
    test_pred_map["rf"] = te_pred_rf
    cv_report["random_forest"] = {"selected": best_rf_lbl, "folds": rf_cv}
    joblib.dump(rf_model, models_dir / "ml_random_forest.joblib")
    logger.info(f"  -> {best_rf_lbl} | Test MAE=${rf_m['MAE']:.3f} | DirAcc={rf_m['Dir_Acc_Pct']:.2f}%")

    # -------------------------------------------------------------------------
    # 3. XGBoost Regressor (TimeSeriesSplit CV + Reg tuning)
    # -------------------------------------------------------------------------
    logger.info("[3/4] Tuning XGBoost Regressor via 5-fold TimeSeriesSplit...")
    xgb_candidates = [
        (
            "XGB(d=2,lr=0.01,n=150)",
            lambda: XGBRegressor(
                n_estimators=150,
                learning_rate=0.01,
                max_depth=2,
                min_child_weight=40,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_lambda=25.0,
                reg_alpha=1.0,
                objective="reg:pseudohubererror",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        ),
        (
            "XGB(d=3,lr=0.015,n=200)",
            lambda: XGBRegressor(
                n_estimators=200,
                learning_rate=0.015,
                max_depth=3,
                min_child_weight=35,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=20.0,
                reg_alpha=0.5,
                objective="reg:pseudohubererror",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        ),
        (
            "XGB(d=4,lr=0.02,n=200)",
            lambda: XGBRegressor(
                n_estimators=200,
                learning_rate=0.02,
                max_depth=4,
                min_child_weight=30,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_lambda=15.0,
                reg_alpha=0.5,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        ),
    ]
    best_xgb_lbl, best_xgb_factory, _, xgb_cv = _tune_with_tscv(X_tr, y_tr, xgb_candidates, n_splits=n_cv_splits)
    xgb_model = best_xgb_factory()
    xgb_model.fit(X_tr, y_tr)
    va_pred_xgb = xgb_model.predict(X_va)
    te_pred_xgb = xgb_model.predict(X_te)
    xgb_m = compute_forecast_metrics(p_curr_te, p_true_te, y_te, te_pred_xgb)
    scoreboard.append({"Family": "Classical ML", "Model": "XGBoost", **xgb_m})
    val_pred_map["xgb"] = va_pred_xgb
    test_pred_map["xgb"] = te_pred_xgb
    cv_report["xgboost"] = {"selected": best_xgb_lbl, "folds": xgb_cv}
    joblib.dump(xgb_model, models_dir / "ml_xgboost.joblib")
    logger.info(f"  -> {best_xgb_lbl} | Test MAE=${xgb_m['MAE']:.3f} | DirAcc={xgb_m['Dir_Acc_Pct']:.2f}%")

    # -------------------------------------------------------------------------
    # 4. Support Vector Regression (Exact RBF Kernel per Ticker via TimeSeriesSplit)
    # -------------------------------------------------------------------------
    logger.info("[4/4] Tuning Exact RBF-Kernel SVR per ticker via 5-fold TimeSeriesSplit...")
    svr_artifacts, va_pred_svr, te_pred_svr, svr_cv = _train_per_ticker_svr(
        train_df, val_eval_df, test_eval_df, feature_cols, n_splits=n_cv_splits
    )
    svr_m = compute_forecast_metrics(p_curr_te, p_true_te, y_te, te_pred_svr)
    scoreboard.append({"Family": "Classical ML", "Model": "SVR (RBF Kernel)", **svr_m})
    val_pred_map["svr"] = va_pred_svr
    test_pred_map["svr"] = te_pred_svr
    cv_report["svr"] = {"per_ticker_best": svr_cv}
    joblib.dump(svr_artifacts, models_dir / "ml_svr_per_ticker.joblib")
    logger.info(f"  -> SVR (RBF) | Test MAE=${svr_m['MAE']:.3f} | DirAcc={svr_m['Dir_Acc_Pct']:.2f}%")

    # -------------------------------------------------------------------------
    # 5. Multi-Day Horizon (5-Day Forward) Model (PRD Section 2.1)
    # -------------------------------------------------------------------------
    logger.info("Training 5-day forward horizon XGBoost model (PRD Section 2.1)...")
    model5, h5_metrics = _train_multiday_horizon5_model(panel, feature_cols, tickers, seed)
    joblib.dump(model5, models_dir / "ml_xgboost_h5.joblib")
    with open(models_dir / "horizon5_metrics.json", "w", encoding="utf-8") as f:
        json.dump(h5_metrics, f, indent=2)

    # -------------------------------------------------------------------------
    # 6. Empirical 90% Prediction Confidence Bands (from Validation Residuals)
    # -------------------------------------------------------------------------
    for key, va_p in val_pred_map.items():
        va_p_price = p_curr_va * np.exp(np.clip(va_p, -0.25, 0.25))
        rel_err = np.abs((p_true_va - va_p_price) / np.maximum(p_curr_va, 1e-8))
        q90_rel_err_map[key] = round(float(np.percentile(rel_err, 90)), 5)

    # Feature importance from Random Forest & XGBoost (top 54 numerical features)
    fi_df = pd.DataFrame(
        {
            "feature": pooled_cols,
            "rf_importance": rf_model.feature_importances_,
            "xgb_importance": xgb_model.feature_importances_,
        }
    )
    fi_df["mean_importance"] = (fi_df["rf_importance"] + fi_df["xgb_importance"]) / 2.0
    fi_df = fi_df.sort_values("mean_importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(models_dir / "ml_feature_importance.csv", index=False)

    # Persist ML Scoreboard, CV Log & Aligned Test Predictions
    ml_sb_df = pd.DataFrame(scoreboard)
    ml_sb_df.to_csv(models_dir / "ml_scoreboard.csv", index=False)

    with open(models_dir / "ml_cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_details": cv_report,
                "val_q90_relative_halfwidth": q90_rel_err_map,
                "horizon5_summary": h5_metrics,
            },
            f,
            indent=2,
        )

    preds_out = test_eval_df[
        ["date", "target_date", "ticker", "Adj Close", "target_adj_close", "target_log_ret_1d", "ret1"]
    ].copy()
    preds_out = preds_out.rename(
        columns={"Adj Close": "curr_adj_close", "target_adj_close": "actual_next_close"}
    )
    for key, r_hat in test_pred_map.items():
        preds_out[f"ret_pred_{key}"] = np.round(r_hat, 6)
        preds_out[f"price_pred_{key}"] = np.round(
            preds_out["curr_adj_close"] * np.exp(np.clip(r_hat, -0.25, 0.25)), 4
        )
    preds_out.to_parquet(models_dir / "ml_test_predictions.parquet", index=False)

    elapsed = time.time() - t0
    print("\n" + "=" * 96)
    print("  NORTHGATE SECTION 8 — CLASSICAL ML BENCHMARK (HELD-OUT ALIGNED TEST SET: 3,610 ROWS)")
    print("=" * 96)
    print(ml_sb_df.to_string(index=False))
    print("-" * 96)
    print(
        f"5-Day Horizon Check -> Naive MAE: ${h5_metrics['naive_random_walk_5d']['MAE']:.3f} "
        f"(Dir {h5_metrics['naive_random_walk_5d']['Dir_Acc_Pct']:.2f}%) | "
        f"XGBoost 5d MAE: ${h5_metrics['xgboost_5d']['MAE']:.3f} "
        f"(Dir {h5_metrics['xgboost_5d']['Dir_Acc_Pct']:.2f}%)"
    )
    print(f"Total Classical ML Training & CV Time: {elapsed:.1f}s")
    print("=" * 96 + "\n")
    logger.info("Section 8 Classical ML workflow completed successfully.")
    return ml_sb_df


if __name__ == "__main__":
    train_classical_ml()
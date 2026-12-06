"""PRD Section 9: Deep Learning Sequence Forecasters (LSTM, GRU, BiLSTM, Transformer in PyTorch)."""
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import make_sequences
from src.models_ml import compute_forecast_metrics
from src.utils import ensure_parent_dir, load_config, set_global_seed, setup_logger

logger = setup_logger("ModelsDL")

ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 9.1 FOUR REQUIRED DEEP LEARNING ARCHITECTURES (PYTORCH)
# =============================================================================
class LSTMForecaster(nn.Module):
    """PRD Listing 9.1: LSTM(64) -> Dropout -> LSTM(32) -> Dropout -> Dense(16, ReLU) -> Dense(1)."""

    def __init__(self, n_features: int, dropout: float = 0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, 64, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        return self.head(out).squeeze(1)


class GRUForecaster(nn.Module):
    """PRD Section 9.1: GRU(64) -> Dropout -> GRU(32) -> Dropout -> Dense(16, ReLU) -> Dense(1)."""

    def __init__(self, n_features: int, dropout: float = 0.2):
        super().__init__()
        self.gru1 = nn.GRU(n_features, 64, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(64, 32, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru1(x)
        out = self.drop1(out)
        out, _ = self.gru2(out)
        out = self.drop2(out[:, -1, :])
        return self.head(out).squeeze(1)


class BiLSTMForecaster(nn.Module):
    """PRD Section 9.1: Bidirectional LSTM -> Dropout -> Dense(16, ReLU) -> Dense(1)."""

    def __init__(self, n_features: int, dropout: float = 0.2):
        super().__init__()
        self.bilstm = nn.LSTM(n_features, 48, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.bilstm(x)
        # Fuse final timestep and mean-pooled sequence representation
        last = out[:, -1, :]
        pooled = out.mean(dim=1)
        feat = self.drop(0.5 * (last + pooled))
        return self.head(feat).squeeze(1)


class SinusoidalPositionalEncoding(nn.Module):
    """PRD Listing 9.2: Fixed sinusoidal positional encoding for temporal sequence order."""

    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerEncoderBlock(nn.Module):
    """PRD Listing 9.2: Multi-Head Self-Attention + Residual/LayerNorm + FFN + Residual/LayerNorm."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, ff_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop1(attn_out))
        f_out = self.ffn(x)
        return self.norm2(x + f_out)


class TransformerForecaster(nn.Module):
    """PRD Section 9.1 & 9.3: Input Proj -> Positional Enc -> 2x Transformer Blocks -> Dense(1)."""

    def __init__(self, n_features: int, d_model: int = 64, n_heads: int = 4, ff_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Linear(n_features, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=128)
        self.block1 = TransformerEncoderBlock(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim, dropout=dropout)
        self.block2 = TransformerEncoderBlock(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(d_model, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.in_proj(x))
        h = self.block1(h)
        h = self.block2(h)
        # Combine final timestep + temporal average pooling
        pooled = self.drop(0.5 * (h[:, -1, :] + h.mean(dim=1)))
        return self.head(pooled).squeeze(1)


# =============================================================================
# SPLIT-INTERNAL SEQUENCE BUILDER (ZERO BOUNDARY LEAKAGE)
# =============================================================================
def build_split_sequences(
    panel: pd.DataFrame, feature_cols: List[str], tickers: List[str], seq_len: int = 60
) -> Dict:
    """Scale features (MinMax) and target (StandardScaler) strictly on train, then window per split."""
    df = panel.copy()
    # Add deterministic one-hot ticker columns so pooled sequence models know ticker context
    dummy_cols = [f"is_{t}" for t in tickers]
    for t in tickers:
        df[f"is_{t}"] = (df["ticker"] == t).astype(np.float32)
    all_cols = feature_cols + dummy_cols

    train_mask = df["split"] == "train"
    # PRD Section 5.4: Fit scalers strictly on TRAIN split ONLY
    x_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    x_scaler.fit(df.loc[train_mask, all_cols].to_numpy(dtype=np.float32))

    y_scaler = StandardScaler()
    y_scaler.fit(df.loc[train_mask, ["target_log_ret_1d"]].to_numpy(dtype=np.float32))

    splits_out = {}
    for sp in ("train", "val", "test"):
        sp_df = df[df["split"] == sp].copy()
        xs_list, ys_list, meta_list = [], [], []

        for t in tickers:
            sub = sp_df[sp_df["ticker"] == t].sort_values("date").reset_index(drop=True)
            X_sc = x_scaler.transform(sub[all_cols].to_numpy(dtype=np.float32)).astype(np.float32)
            # Clip unseen extreme test spikes moderately to preserve neural numerical stability
            X_sc = np.clip(X_sc, -0.5, 1.5)
            y_sc = y_scaler.transform(sub[["target_log_ret_1d"]].to_numpy(dtype=np.float32)).ravel().astype(np.float32)

            X_seq, y_seq = make_sequences(X_sc, y_sc, L=seq_len, horizon=1)
            xs_list.append(X_seq)
            ys_list.append(y_seq)
            meta_list.append(sub.iloc[seq_len - 1 :][["date", "target_date", "ticker", "Adj Close", "target_adj_close", "target_log_ret_1d"]])

        X_all = np.concatenate(xs_list, axis=0)
        y_all = np.concatenate(ys_list, axis=0)
        meta_all = pd.concat(meta_list, ignore_index=True)

        # Sort strictly chronologically by (date, ticker) -> preserves temporal order with shuffle=False
        order = np.lexsort((meta_all["ticker"].values, meta_all["date"].values))
        splits_out[sp] = {
            "X": X_all[order],
            "y_scaled": y_all[order],
            "meta": meta_all.iloc[order].reset_index(drop=True),
        }

    return {
        "splits": splits_out,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "feature_cols": all_cols,
    }


def train_single_dl_model(
    name: str,
    model: nn.Module,
    bundle: Dict,
    dl_cfg: Dict,
    device: torch.device,
    seed: int,
) -> Dict:
    """Train one PyTorch model with Huber loss, Early Stopping, LR scheduler & shuffle=False."""
    set_global_seed(seed)
    tr = bundle["splits"]["train"]
    va = bundle["splits"]["val"]
    te = bundle["splits"]["test"]
    y_scaler: StandardScaler = bundle["y_scaler"]

    # PRD Listing 9.1: shuffle=False preserves chronological order
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(tr["X"]), torch.from_numpy(tr["y_scaled"])),
        batch_size=dl_cfg["batch_size"],
        shuffle=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(va["X"]), torch.from_numpy(va["y_scaled"])),
        batch_size=256,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(te["X"])),
        batch_size=256,
        shuffle=False,
    )

    model = model.to(device)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=dl_cfg["learning_rate"], weight_decay=dl_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_cnt = 0
    max_epochs = min(int(dl_cfg["epochs"]), 45)
    patience = min(int(dl_cfg["patience"]), 8)
    history = []

    logger.info(f"--- Training {name} on {device} (max {max_epochs} epochs, patience={patience}) ---")
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum, tr_batches = 0.0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            tr_batches += 1

        model.eval()
        va_loss_sum, va_batches = 0.0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                va_loss_sum += float(criterion(model(bx), by).item())
                va_batches += 1

        tr_loss = tr_loss_sum / max(tr_batches, 1)
        va_loss = va_loss_sum / max(va_batches, 1)
        curr_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(va_loss)

        history.append(
            {
                "model": name,
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(va_loss, 6),
                "lr": curr_lr,
            }
        )

        if epoch == 1 or epoch % 5 == 0 or va_loss < best_val_loss - 1e-4:
            logger.info(
                f"  [{name}] Epoch {epoch:02d}/{max_epochs} | TrainLoss={tr_loss:.5f} | ValLoss={va_loss:.5f} | LR={curr_lr:.5f}"
            )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                logger.info(f"  [{name}] Early stopping at epoch {epoch} (best ValLoss={best_val_loss:.5f})")
                break

    # Restore best weights & evaluate on validation and held-out test sets
    model.load_state_dict(best_state)
    model.eval()

    def _predict_loader(loader):
        preds = []
        with torch.no_grad():
            for batch in loader:
                bx = batch[0].to(device)
                preds.append(model(bx).cpu().numpy())
        p_sc = np.concatenate(preds).reshape(-1, 1)
        return y_scaler.inverse_transform(p_sc).ravel()

    va_ret_pred = _predict_loader(val_loader)
    te_ret_pred = _predict_loader(test_loader)

    va_meta = va["meta"]
    te_meta = te["meta"]

    va_p_pred = va_meta["Adj Close"].values * np.exp(np.clip(va_ret_pred, -0.25, 0.25))
    va_rel_err = np.abs((va_meta["target_adj_close"].values - va_p_pred) / np.maximum(va_meta["Adj Close"].values, 1e-8))
    q90_hw = round(float(np.percentile(va_rel_err, 90)), 5)

    test_metrics = compute_forecast_metrics(
        te_meta["Adj Close"].values,
        te_meta["target_adj_close"].values,
        te_meta["target_log_ret_1d"].values,
        te_ret_pred,
    )

    return {
        "model": model,
        "history": history,
        "test_metrics": test_metrics,
        "test_ret_pred": te_ret_pred,
        "val_q90_rel_hw": q90_hw,
        "best_val_loss": round(best_val_loss, 6),
        "epochs_ran": len(history),
    }


def _plot_benchmark_and_loss_curves(
    all_bench: pd.DataFrame, dl_hist: pd.DataFrame, fig_dir: Path
) -> None:
    """Generate publication-quality ML vs DL comparison and DL train/val loss curve figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid", context="notebook")

    # Figure 7: 9-Model Benchmark (MAE & Directional Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    order_mae = all_bench.sort_values("MAE")
    sns.barplot(data=order_mae, y="Model", x="MAE", hue="Family", ax=axes[0], palette="viridis")
    axes[0].set_title("Held-Out Test MAE in USD (Lower is Better)")
    axes[0].set_ylabel("")
    axes[0].set_xlabel("MAE ($)")

    order_dir = all_bench.sort_values("Dir_Acc_Pct", ascending=False)
    sns.barplot(data=order_dir, y="Model", x="Dir_Acc_Pct", hue="Family", ax=axes[1], palette="viridis")
    axes[1].axvline(50.0, color="#ef4444", linestyle="--", linewidth=1.2, label="50% Coin Flip")
    axes[1].set_title("Held-Out Test Directional Accuracy % (Higher is Better)")
    axes[1].set_ylabel("")
    axes[1].set_xlabel("Directional Accuracy (%)")
    axes[1].set_xlim(42, max(60, float(all_bench["Dir_Acc_Pct"].max()) + 3))

    fig.suptitle("Figure 7: Classical ML vs PyTorch Deep Learning Headline Benchmark (3,610 Test Forecasts)", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(fig_dir / "07_ml_vs_dl_benchmark.png", dpi=150)
    plt.close()

    # Figure 8: Train vs Validation Huber Loss Curves across all 4 DL Architectures
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    arch_names = ["LSTM", "GRU", "Bidirectional LSTM", "Transformer"]
    for ax, aname in zip(axes.flat, arch_names):
        sub = dl_hist[dl_hist["model"] == aname]
        ax.plot(sub["epoch"], sub["train_loss"], label="Train Huber Loss", color="#0ea5e9", linewidth=2)
        ax.plot(sub["epoch"], sub["val_loss"], label="Validation Huber Loss", color="#f59e0b", marker="o", markersize=3.5)
        ax.set_title(f"{aname} — Learning Curve (Early Stopping)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Huber Loss (Scaled Returns)")
        ax.legend()
    fig.suptitle("Figure 8: Deep Learning Overfitting / Underfitting Diagnostics (Train vs Val Loss)", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig(fig_dir / "08_dl_loss_curves.png", dpi=150)
    plt.close()


def train_deep_learning_models(config_path: str = "config.yaml") -> pd.DataFrame:
    """Train all 4 PyTorch sequence models and produce the complete 9-row PRD benchmark."""
    t0 = time.time()
    config = load_config(config_path)
    seed = config["project"]["random_seed"]
    set_global_seed(seed)

    feat_path = ROOT / config["paths"]["features_panel"]
    meta_path = ROOT / config["paths"]["feature_meta"]
    models_dir = ROOT / config["paths"]["models_dir"]
    fig_dir = ROOT / config["paths"]["figures_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(feat_path)
    panel["date"] = pd.to_datetime(panel["date"])
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = meta["feature_columns"]
    tickers = meta["tickers"]
    seq_len = config["features"]["sequence_length"]
    dl_cfg = config["deep_learning"]

    logger.info(f"Building leakage-free L={seq_len} sliding windows across {len(tickers)} equities...")
    bundle = build_split_sequences(panel, feature_cols, tickers, seq_len=seq_len)
    n_feat = bundle["splits"]["train"]["X"].shape[2]
    logger.info(
        f"Sequence tensor shapes -> Train: {bundle['splits']['train']['X'].shape} | "
        f"Val: {bundle['splits']['val']['X'].shape} | Test: {bundle['splits']['test']['X'].shape}"
    )

    joblib.dump(
        {
            "x_scaler": bundle["x_scaler"],
            "y_scaler": bundle["y_scaler"],
            "feature_cols": bundle["feature_cols"],
            "seq_length": seq_len,
        },
        models_dir / "dl_scalers.joblib",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dropout = float(dl_cfg["dropout"])

    architectures = [
        ("LSTM", "lstm", LSTMForecaster(n_feat, dropout=dropout)),
        ("GRU", "gru", GRUForecaster(n_feat, dropout=dropout)),
        ("Bidirectional LSTM", "bilstm", BiLSTMForecaster(n_feat, dropout=dropout)),
        ("Transformer", "transformer", TransformerForecaster(n_feat, d_model=64, n_heads=4, ff_dim=64, dropout=0.15)),
    ]

    dl_rows = []
    all_hist = []
    dl_q90 = {}
    dl_diag = {}
    te_meta = bundle["splits"]["test"]["meta"].copy()

    # Load ML test predictions to verify exact 1-to-1 row alignment
    ml_preds_path = models_dir / "ml_test_predictions.parquet"
    if not ml_preds_path.exists():
        raise FileNotFoundError("Run python src/models_ml.py before src/models_dl.py.")
    merged_preds = pd.read_parquet(ml_preds_path)
    merged_preds["date"] = pd.to_datetime(merged_preds["date"])
    assert len(merged_preds) == len(te_meta), "Test alignment mismatch between ML and DL!"
    assert (merged_preds["ticker"].values == te_meta["ticker"].values).all(), "Ticker ordering mismatch!"
    assert (merged_preds["date"].values == te_meta["date"].values).all(), "Date ordering mismatch!"

    for idx, (label, key, net) in enumerate(architectures):
        res = train_single_dl_model(label, net, bundle, dl_cfg, device, seed=seed + idx)
        torch.save(res["model"].state_dict(), models_dir / f"dl_{key}.pt")
        dl_rows.append({"Family": "Deep Learning (PyTorch)", "Model": label, **res["test_metrics"]})
        all_hist.extend(res["history"])
        dl_q90[key] = res["val_q90_rel_hw"]
        dl_diag[label] = {
            "best_val_huber_loss": res["best_val_loss"],
            "epochs_before_stop": res["epochs_ran"],
            "val_q90_rel_halfwidth": res["val_q90_rel_hw"],
        }

        r_hat = res["test_ret_pred"]
        merged_preds[f"ret_pred_{key}"] = np.round(r_hat, 6)
        merged_preds[f"price_pred_{key}"] = np.round(
            merged_preds["curr_adj_close"] * np.exp(np.clip(r_hat, -0.25, 0.25)), 4
        )

    # Save DL training history & merged predictions across ALL 9 models
    dl_hist_df = pd.DataFrame(all_hist)
    dl_hist_df.to_csv(models_dir / "dl_training_history.csv", index=False)
    merged_preds.to_parquet(models_dir / "test_predictions_all_models.parquet", index=False)

    # Combine ML + DL into the PRD Section 9.5 Headline 9-Row Benchmark Table
    ml_sb = pd.read_csv(models_dir / "ml_scoreboard.csv")
    dl_sb = pd.DataFrame(dl_rows)
    all_bench = pd.concat([ml_sb, dl_sb], ignore_index=True)
    all_bench.to_csv(models_dir / "all_models_benchmark.csv", index=False)

    # Determine best overall forecaster (by MAE among non-baseline models)
    non_base = all_bench[all_bench["Family"] != "Baseline"].copy()
    best_row = non_base.sort_values(["MAE", "RMSE"]).iloc[0]
    naive_row = all_bench[all_bench["Model"] == "Naive Random Walk"].iloc[0]

    # Map model display name -> column key for downstream portfolio/dashboard
    name_to_key = {
        "Linear / Ridge Regression": "ridge",
        "Random Forest": "rf",
        "XGBoost": "xgb",
        "SVR (RBF Kernel)": "svr",
        "LSTM": "lstm",
        "GRU": "gru",
        "Bidirectional LSTM": "bilstm",
        "Transformer": "transformer",
    }
    best_key = name_to_key[best_row["Model"]]

    # Per-ticker breakdown for best model vs Naive Random Walk
    per_ticker_rows = []
    for t in tickers:
        sub = merged_preds[merged_preds["ticker"] == t]
        nm = compute_forecast_metrics(
            sub["curr_adj_close"].values,
            sub["actual_next_close"].values,
            sub["target_log_ret_1d"].values,
            np.zeros(len(sub)),
            dir_pred_override=sub["ret1"].values,
        )
        bm = compute_forecast_metrics(
            sub["curr_adj_close"].values,
            sub["actual_next_close"].values,
            sub["target_log_ret_1d"].values,
            sub[f"ret_pred_{best_key}"].values,
        )
        per_ticker_rows.append(
            {
                "ticker": t,
                "naive_mae": nm["MAE"],
                "best_model_mae": bm["MAE"],
                "best_model_rmse": bm["RMSE"],
                "best_model_mape": bm["MAPE"],
                "best_model_r2": bm["R2"],
                "naive_dir_acc": nm["Dir_Acc_Pct"],
                "best_model_dir_acc": bm["Dir_Acc_Pct"],
            }
        )
    pd.DataFrame(per_ticker_rows).to_csv(models_dir / "benchmark_per_ticker.csv", index=False)

    # Save governance summary for Day 4 & Day 5
    with open(models_dir / "ml_cv_summary.json", "r", encoding="utf-8") as f:
        ml_meta = json.load(f)
    q90_all = {**ml_meta["val_q90_relative_halfwidth"], **dl_q90}

    summary_payload = {
        "best_model_name": str(best_row["Model"]),
        "best_model_family": str(best_row["Family"]),
        "best_model_key": best_key,
        "best_model_metrics": best_row.to_dict(),
        "naive_baseline_metrics": naive_row.to_dict(),
        "beats_naive_mae": bool(best_row["MAE"] < naive_row["MAE"]),
        "beats_naive_dir_acc": bool(best_row["Dir_Acc_Pct"] > naive_row["Dir_Acc_Pct"]),
        "val_q90_relative_halfwidth": q90_all,
        "dl_diagnostics": dl_diag,
    }
    with open(models_dir / "forecasting_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    _plot_benchmark_and_loss_curves(all_bench, dl_hist_df, fig_dir)

    elapsed = time.time() - t0
    print("\n" + "=" * 102)
    print("  NORTHGATE SECTION 9.5 — COMPLETE 9-MODEL HEADLINE BENCHMARK (IDENTICAL 3,610 TEST FORECASTS)")
    print("=" * 102)
    print(all_bench.to_string(index=False))
    print("-" * 102)
    print(
        f"Best Forecaster : {best_row['Model']} ({best_row['Family']}) | "
        f"MAE=${best_row['MAE']:.4f} vs Naive=${naive_row['MAE']:.4f} "
        f"({'BEATS NAIVE' if summary_payload['beats_naive_mae'] else 'BELOW NAIVE'}) | "
        f"DirAcc={best_row['Dir_Acc_Pct']:.2f}% vs Naive={naive_row['Dir_Acc_Pct']:.2f}% "
        f"({'BEATS NAIVE' if summary_payload['beats_naive_dir_acc'] else 'BELOW NAIVE'})"
    )
    print(f"Saved Figures   : reports/figures/07_ml_vs_dl_benchmark.png & 08_dl_loss_curves.png")
    print(f"Total DL Time   : {elapsed:.1f}s")
    print("=" * 102 + "\n")
    logger.info("Section 9 Deep Learning workflow & 9-model benchmark completed successfully.")
    return all_bench


if __name__ == "__main__":
    train_deep_learning_models()
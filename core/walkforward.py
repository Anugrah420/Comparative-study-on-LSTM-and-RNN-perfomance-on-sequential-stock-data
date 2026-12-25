import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Any, Tuple, Callable

from core import config
from core.train import seed_everything, train_one_model


def _make_sequences(X: np.ndarray, y: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(window, len(X)):
        xs.append(X[i - window : i])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def run_walkforward(
    df: pd.DataFrame,
    feature_cols: List[str],
    horizon: str,
    model_name: str,
    model_factory: Callable[[int], torch.nn.Module],
    device: torch.device,
    n_seeds: int = config.DEFAULT_SEEDS,
    collect_gates: bool = False,
    retrain_every_override: int | None = None,
    smoke: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    epochs = 2 if smoke else config.EPOCHS
    window = 20 if smoke else config.WINDOW

    if retrain_every_override is not None:
        retrain_every = retrain_every_override
    elif horizon == "longterm":
        retrain_every = 150 if smoke else config.LT_RETRAIN_EVERY
    else:
        retrain_every = 120 if smoke else 130

    dates = df.index
    X_raw = df[feature_cols].values.astype(np.float32)
    y_raw = df["next_ret"].values.astype(np.float32)
    close = df["close"].values.astype(np.float64)

    if smoke:
        first_oos_idx = max(window + 60, int(len(df) * 0.45))
    elif horizon == "longterm":
        oos_mask = dates >= pd.Timestamp(config.LT_FIRST_OOS_DATE)
        first_oos_idx = int(np.argmax(oos_mask))
    else:
        first_oos_idx = max(window + 80, int(len(df) * config.ID_INIT_TRAIN_FRAC))

    preds_rows = []
    best_epochs = []
    param_count = None
    fold = 0

    for start_idx in range(first_oos_idx, len(df), retrain_every):
        end_idx = min(start_idx + retrain_every, len(df))
        fold += 1

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_raw[:start_idx])
        X_oos_full = scaler.transform(X_raw[start_idx - window : end_idx])

        X_seq_tr, y_seq_tr = _make_sequences(X_train_scaled, y_raw[:start_idx], window)
        split = max(1, int(len(X_seq_tr) * (1.0 - config.VAL_FRACTION)))
        X_tr, y_tr = X_seq_tr[:split], y_seq_tr[:split]
        X_va, y_va = X_seq_tr[split:], y_seq_tr[split:]

        X_seq_oos, _ = _make_sequences(X_oos_full, y_raw[start_idx - window : end_idx], window)
        X_oos_t = torch.from_numpy(X_seq_oos).float().to(device)

        exp_ens, ret_ens, forget_ens = [], [], []
        for s in range(n_seeds):
            seed_everything(config.BASE_SEED + fold * 100 + s)
            model = model_factory(len(feature_cols))
            if param_count is None:
                param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            model, best_ep = train_one_model(model, X_tr, y_tr, X_va, y_va, device, epochs=epochs)
            best_epochs.append(best_ep)

            model.eval()
            with torch.no_grad():
                if collect_gates:
                    e_t, r_t, g_dict = model(X_oos_t, return_gates=True)
                    forget_ens.append(g_dict["forget_mean"].cpu().numpy())
                else:
                    e_t, r_t = model(X_oos_t)
                exp_ens.append(e_t.cpu().numpy())
                ret_ens.append(r_t.cpu().numpy())

        exp_avg = np.mean(exp_ens, axis=0)
        ret_avg = np.mean(ret_ens, axis=0)
        fg_avg = np.mean(forget_ens, axis=0) if collect_gates else np.full_like(exp_avg, np.nan)

        fmt = "%Y-%m-%d" if horizon == "longterm" else "%Y-%m-%d %H:%M:%S"
        for i in range(end_idx - start_idx):
            idx = start_idx + i
            preds_rows.append({
                "date": dates[idx].strftime(fmt),
                "close": close[idx],
                "actual_next_ret": float(y_raw[idx]),
                "pred_ret": float(ret_avg[i]),
                "exposure": float(exp_avg[i]),
                "forget_gate": float(fg_avg[i]),
                "fold": fold,
            })

    oos_df = pd.DataFrame(preds_rows)
    meta = {
        "horizon": horizon,
        "model": model_name,
        "folds": fold,
        "n_seeds": n_seeds,
        "param_count": param_count,
        "median_best_epoch": float(np.median(best_epochs)) if best_epochs else 0.0,
        "first_oos_date": oos_df["date"].iloc[0],
        "last_oos_date": oos_df["date"].iloc[-1],
    }
    print(f"[walkforward:{horizon}:{model_name}] folds={fold}, params={param_count:,}, "
          f"median_best_epoch={meta['median_best_epoch']:.1f}, "
          f"OOS={meta['first_oos_date']} to {meta['last_oos_date']}")
    return oos_df, meta

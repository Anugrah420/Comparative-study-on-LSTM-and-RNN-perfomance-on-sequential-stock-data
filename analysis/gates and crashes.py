"""LSTM forget-gate placebo test and out-of-sample crash-zone performance."""
import numpy as np
import pandas as pd
from typing import Dict, Any

from core import config


def analyze_lstm_gates(oos_df: pd.DataFrame) -> Dict[str, Any]:
    if "forget_gate" not in oos_df.columns or oos_df["forget_gate"].isna().all():
        return {"available": False}
    fg = oos_df["forget_gate"].values
    ret = pd.Series(oos_df["actual_next_ret"].values)
    vol50 = ret.rolling(50).std().fillna(0.0).values
    vol200 = ret.rolling(200).std().fillna(0.0).values
    c50 = float(np.corrcoef(fg, vol50)[0, 1]) if np.std(fg) > 1e-12 else 0.0
    c200 = float(np.corrcoef(fg, vol200)[0, 1]) if np.std(fg) > 1e-12 else 0.0
    return {
        "available": True,
        "mean_forget_gate": round(float(np.mean(fg)), 4),
        "std_forget_gate": round(float(np.std(fg)), 4),
        "corr_with_50_vol_placebo": round(c50, 4),
        "corr_with_200_vol": round(c200, 4),
    }


def analyze_crash_zones(eq_df: pd.DataFrame, bh_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    dates = pd.to_datetime(eq_df["date"])
    strat_eq = pd.Series(eq_df["equity"].values, index=dates)
    bh_eq = pd.Series(bh_df["equity"].values, index=dates)
    pos = pd.Series(eq_df["position"].values, index=dates)

    out = {}
    for name, (start, end) in config.CRASH_WINDOWS.items():
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        if mask.sum() < 5:
            continue
        se = strat_eq.loc[mask.values]
        be = bh_eq.loc[mask.values]
        out[name] = {
            "strategy_ret_pct": round(float((se.iloc[-1] / se.iloc[0] - 1.0) * 100.0), 2),
            "bh_ret_pct": round(float((be.iloc[-1] / be.iloc[0] - 1.0) * 100.0), 2),
            "avg_exposure_pct": round(float(pos.loc[mask.values].mean() * 100.0), 1),
        }
    return out

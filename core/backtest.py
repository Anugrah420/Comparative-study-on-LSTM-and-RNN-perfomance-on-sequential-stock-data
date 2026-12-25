import numpy as np
import pandas as pd
from typing import Tuple, Dict

from core import config


def simulate_exposure(
    dates: pd.Series,
    returns: np.ndarray,
    target_exposure: np.ndarray,
    rebalance_band: float = config.REBALANCE_BAND,
    cost_per_side: float = config.COST_PER_SIDE,
    initial_capital: float = config.INITIAL_CAPITAL,
) -> Tuple[pd.DataFrame, int]:
    n = len(returns)
    equity = np.empty(n, dtype=np.float64)
    pos_hist = np.empty(n, dtype=np.float64)
    strat_rets = np.empty(n, dtype=np.float64)

    curr_pos = 0.0
    cap = initial_capital
    trades = 0

    for i in range(n):
        tgt = float(np.clip(target_exposure[i], 0.0, 1.0))
        if i == 0 or abs(tgt - curr_pos) >= rebalance_band:
            turnover = abs(tgt - curr_pos)
            if turnover > 1e-6:
                cap *= (1.0 - turnover * cost_per_side)
                trades += 1
            curr_pos = tgt

        r = curr_pos * float(returns[i])
        cap *= (1.0 + r)
        equity[i] = cap
        pos_hist[i] = curr_pos
        strat_rets[i] = r

    return pd.DataFrame({
        "date": dates.values,
        "equity": equity,
        "position": pos_hist,
        "strat_ret": strat_rets,
    }), trades


def run_benchmarks(
    oos_df: pd.DataFrame,
    full_close: pd.Series,
    avg_model_exposure: float,
    periods_per_year: int = 252,
    horizon: str = "longterm",
) -> Dict[str, Tuple[pd.DataFrame, int]]:
    dates = oos_df["date"]
    rets = oos_df["actual_next_ret"].values
    n = len(rets)
    idx_dt = pd.to_datetime(dates)

    bh_df, bh_trades = simulate_exposure(dates, rets, np.ones(n))
    const_df, const_trades = simulate_exposure(dates, rets, np.full(n, avg_model_exposure))

    ma_win = 200 if horizon == "longterm" else 50
    ma_label = "sma200" if horizon == "longterm" else "sma50"
    sma = full_close.rolling(ma_win).mean()
    above_sma = (full_close > sma).astype(float).reindex(idx_dt).fillna(1.0).values
    sma_df, sma_trades = simulate_exposure(dates, rets, above_sma)

    realized_vol = full_close.pct_change().rolling(20).std() * np.sqrt(periods_per_year)
    vt_exp = (config.VOL_TARGET / realized_vol.replace(0, np.nan)).clip(0.0, 1.0)
    vt_arr = vt_exp.reindex(idx_dt).fillna(1.0).values
    vt_df, vt_trades = simulate_exposure(dates, rets, vt_arr)

    return {
        "buy_and_hold": (bh_df, bh_trades),
        "constant_exposure": (const_df, const_trades),
        ma_label: (sma_df, sma_trades),
        "vol_target_10": (vt_df, vt_trades),
    }

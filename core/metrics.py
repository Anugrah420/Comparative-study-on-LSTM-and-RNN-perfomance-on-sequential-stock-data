import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from core import config


def format_inr(value: float) -> str:
    neg = value < 0
    s = f"{abs(value):.2f}"
    whole, dec = s.split(".")
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        whole = ",".join(reversed(parts)) + "," + last3
    return f"{'-' if neg else ''}{whole}.{dec}"


def _spearman_no_scipy(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def compute_metrics(
    eq_df: pd.DataFrame,
    trades: int,
    actual_ret: np.ndarray,
    pred_ret: np.ndarray,
    close: np.ndarray,
    periods_per_year: int = 252,
    initial_capital: float = config.INITIAL_CAPITAL,
) -> Dict[str, Any]:
    equity = eq_df["equity"].values
    strat_ret = eq_df["strat_ret"].values
    pos = eq_df["position"].values

    total_roi = (equity[-1] / initial_capital - 1.0) * 100.0
    years = max(len(equity) / periods_per_year, 1e-6)
    cagr = ((equity[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    net_profit = equity[-1] - initial_capital

    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    mdd = float(dd.min() * 100.0)
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0

    std = np.std(strat_ret, ddof=1)
    sharpe = float((np.mean(strat_ret) / std) * np.sqrt(periods_per_year)) if std > 1e-12 else 0.0

    downside = strat_ret[strat_ret < 0]
    dstd = np.std(downside, ddof=1) if len(downside) > 1 else 0.0
    sortino = float((np.mean(strat_ret) / dstd) * np.sqrt(periods_per_year)) if dstd > 1e-12 else 0.0

    var95_pct = float(np.percentile(strat_ret, 5) * 100.0)
    var95_inr = float(equity[-1] * (var95_pct / 100.0))

    gains = strat_ret[strat_ret > 0].sum()
    losses = abs(strat_ret[strat_ret < 0].sum())
    profit_factor = float(gains / losses) if losses > 1e-12 else 0.0

    dir_acc = float(np.mean(np.sign(pred_ret) == np.sign(actual_ret)) * 100.0)
    pred_price = close * (1.0 + pred_ret)
    actual_price = close * (1.0 + actual_ret)
    rmse_usd = float(np.sqrt(np.mean((pred_price - actual_price) ** 2)))
    mape = float(np.mean(np.abs((pred_price - actual_price) / np.maximum(actual_price, 1e-8))) * 100.0)

    return {
        "Total ROI (%)": round(total_roi, 2),
        "CAGR (%)": round(cagr, 2),
        "Net Profit (INR)": round(net_profit, 2),
        "Directional Accuracy (%)": round(dir_acc, 2),
        "Profit Factor": round(profit_factor, 3),
        "Total Trades": int(trades),
        "Avg Exposure (%)": round(float(np.mean(pos) * 100.0), 2),
        "MDD (%)": round(mdd, 2),
        "Calmar": round(calmar, 3),
        "VaR95 (%)": round(var95_pct, 2),
        "VaR95 (INR)": round(var95_inr, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "RMSE (USD)": round(rmse_usd, 3),
        "MAPE (%)": round(mape, 3),
    }


def compute_skill_diagnostics(actual_ret: np.ndarray, pred_ret: np.ndarray) -> Dict[str, float]:
    pearson = float(np.corrcoef(pred_ret, actual_ret)[0, 1]) if np.std(pred_ret) > 1e-12 else 0.0
    spearman = _spearman_no_scipy(pred_ret, actual_ret)
    base_up_rate = float(np.mean(actual_ret > 0) * 100.0)
    dir_acc = float(np.mean((pred_ret > 0) == (actual_ret > 0)) * 100.0)
    return {
        "pearson_r": round(pearson, 4),
        "spearman_rho": round(spearman, 4),
        "directional_accuracy_pct": round(dir_acc, 2),
        "up_day_base_rate_pct": round(base_up_rate, 2),
    }


def sharpe_bootstrap_diff(
    ret_strat: np.ndarray,
    ret_bench: np.ndarray,
    periods_per_year: int = 252,
    block: int = config.BOOTSTRAP_BLOCK,
    iters: int = config.BOOTSTRAP_ITERS,
    seed: int = config.BASE_SEED,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(ret_strat)
    n_blocks = int(np.ceil(n / block))
    diffs = np.empty(iters, dtype=np.float64)
    for b in range(iters):
        starts = rng.integers(0, max(1, n - block), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        rs, rb = ret_strat[idx], ret_bench[idx]
        ss = (rs.mean() / (rs.std(ddof=1) + 1e-12)) * np.sqrt(periods_per_year)
        sb = (rb.mean() / (rb.std(ddof=1) + 1e-12)) * np.sqrt(periods_per_year)
        diffs[b] = ss - sb
    return round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)

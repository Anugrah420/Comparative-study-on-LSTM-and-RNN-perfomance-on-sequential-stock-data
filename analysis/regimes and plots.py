"""Volatility-regime slicing and tearsheet charts (equity, underwater drawdown, monthly heatmap)."""
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_volatility_regimes(
    eq_df: pd.DataFrame,
    actual_ret: np.ndarray,
    periods_per_year: int = 252,
) -> Dict[str, Dict[str, float]]:
    vol = pd.Series(actual_ret).rolling(20).std().bfill().values
    med = float(np.median(vol))
    strat_ret = eq_df["strat_ret"].values
    pos = eq_df["position"].values

    out = {}
    for label, mask in [("low_vol", vol <= med), ("high_vol", vol > med)]:
        sr = strat_ret[mask]
        if len(sr) < 5:
            continue
        std = float(np.std(sr, ddof=1))
        sharpe = (float(np.mean(sr)) / std) * np.sqrt(periods_per_year) if std > 1e-12 else 0.0
        out[label] = {
            "bars": int(mask.sum()),
            "sharpe": round(sharpe, 3),
            "avg_exposure_pct": round(float(np.mean(pos[mask]) * 100.0), 1),
        }
    return out


def save_tearsheet_plots(lt_curves: Dict[str, pd.DataFrame], id_curves: Dict[str, pd.DataFrame], out_dir: Path) -> Dict[str, str]:
    paths = {}

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for col, (title, curves) in enumerate([("Long-Term (Daily)", lt_curves), ("Intraday", id_curves)]):
        ax_eq, ax_dd = axes[0, col], axes[1, col]
        if curves:
            for lbl, cdf in curves.items():
                dt = pd.to_datetime(cdf["date"])
                eq = cdf["equity"].values
                dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
                ax_eq.plot(dt, eq, label=lbl, linewidth=1.35)
                ax_dd.plot(dt, dd, label=lbl, linewidth=1.15)
                ax_dd.fill_between(dt, dd, 0, alpha=0.08)
            ax_eq.legend(fontsize=8)
        else:
            ax_eq.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax_eq.transAxes)
        ax_eq.set_title(f"{title} — Equity Curve (INR)")
        ax_eq.set_ylabel("Portfolio Value (INR)")
        ax_eq.grid(alpha=0.25)
        ax_dd.set_title(f"{title} — Underwater Drawdown (%)")
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.grid(alpha=0.25)

    plt.tight_layout()
    p1 = out_dir / "equity_and_drawdown.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["equity_dd"] = p1.name

    if lt_curves:
        key = "LSTM" if "LSTM" in lt_curves else next(iter(lt_curves))
        cdf = lt_curves[key].copy()
        cdf["dt"] = pd.to_datetime(cdf["date"])
        cdf = cdf.set_index("dt")
        monthly = (1.0 + cdf["strat_ret"]).resample("ME").prod() - 1.0
        mdf = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.values * 100.0})
        piv = mdf.pivot_table(index="year", columns="month", values="ret", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.45 * len(piv))))
        im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn", vmin=-8, vmax=8)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"M{m}" for m in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="black")
        plt.colorbar(im, ax=ax, label="Monthly Return (%)")
        ax.set_title(f"Long-Term {key} — Monthly Return Heatmap (%)")
        plt.tight_layout()
        p2 = out_dir / "monthly_returns_heatmap.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        paths["heatmap"] = p2.name

    return paths

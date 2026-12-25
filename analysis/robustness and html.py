"""Transaction-cost sensitivity sweep, Monte Carlo bootstrap fan, and offline HTML report."""
import base64
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import config
from core.backtest import simulate_exposure


def run_cost_sensitivity_sweep(
    dates: pd.Series,
    returns: np.ndarray,
    exposure: np.ndarray,
    periods_per_year: int = 252,
) -> Dict[str, Dict[str, float]]:
    out = {}
    for bps in config.COST_SWEEP_BPS:
        eq_df, trades = simulate_exposure(dates, returns, exposure, cost_per_side=bps / 10_000.0)
        sr = eq_df["strat_ret"].values
        std = float(np.std(sr, ddof=1))
        sharpe = (float(np.mean(sr)) / std) * np.sqrt(periods_per_year) if std > 1e-12 else 0.0
        roi = (eq_df["equity"].iloc[-1] / config.INITIAL_CAPITAL - 1.0) * 100.0
        out[f"{bps}bps"] = {"sharpe": round(sharpe, 3), "roi_pct": round(roi, 2), "trades": int(trades)}
    return out


def save_robustness_plots(all_results: List[Dict[str, Any]], all_curves: Dict[str, pd.DataFrame], out_dir: Path) -> Dict[str, str]:
    paths = {}

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bps_vals = config.COST_SWEEP_BPS
    for res in all_results:
        lbl = res.get("label", f"{res['meta']['model'].upper()} ({res['horizon']})")
        cs = res["analysis"]["cost_sweep"]
        sharpes = [cs[f"{b}bps"]["sharpe"] for b in bps_vals]
        ax.plot(bps_vals, sharpes, marker="o", linewidth=1.8, label=lbl)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("Transaction-Cost Sensitivity Sweep (0 to 20 bps per side)")
    ax.set_xlabel("One-Way Transaction Cost (bps)")
    ax.set_ylabel("Out-of-Sample Annualized Sharpe")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p3 = out_dir / "cost_sensitivity.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["cost_sweep"] = p3.name

    if all_curves:
        key = next(iter(all_curves))
        cdf = all_curves[key]
        rets = cdf["strat_ret"].values
        n = len(rets)
        rng = np.random.default_rng(config.BASE_SEED)
        block = min(config.BOOTSTRAP_BLOCK, max(2, n // 4))
        n_blocks = int(np.ceil(n / block))
        paths_mc = np.empty((300, n), dtype=np.float64)
        for i in range(300):
            starts = rng.integers(0, max(1, n - block), size=n_blocks)
            idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
            paths_mc[i] = config.INITIAL_CAPITAL * np.cumprod(1.0 + rets[idx])

        p5, p25, p50, p75, p95 = np.percentile(paths_mc, [5, 25, 50, 75, 95], axis=0)
        x = np.arange(n)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.fill_between(x, p5, p95, alpha=0.18, color="tab:blue", label="5th–95th %ile")
        ax.fill_between(x, p25, p75, alpha=0.32, color="tab:blue", label="25th–75th %ile")
        ax.plot(x, p50, color="navy", linewidth=1.6, label="Bootstrap Median")
        ax.plot(x, cdf["equity"].values, color="darkorange", linewidth=1.5, linestyle="--", label=f"Observed ({key})")
        ax.set_title(f"Block-Bootstrap Monte Carlo Equity Fan — {key}")
        ax.set_xlabel("Out-of-Sample Step")
        ax.set_ylabel("Portfolio Value (INR)")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        p4 = out_dir / "montecarlo_fan.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        paths["mc_fan"] = p4.name

    return paths


def _img_to_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_html_report(
    summary_df: pd.DataFrame,
    all_results: List[Dict[str, Any]],
    img_paths: Dict[str, str],
    integrity_notes: List[str],
    out_dir: Path,
) -> Path:
    table_html = summary_df.to_html(index=False, classes="kpi-table", border=0)
    notes_html = "".join(f"<li>{n}</li>" for n in integrity_notes)

    imgs_html = ""
    for title, fname in [
        ("Equity Curves & Underwater Drawdowns", img_paths.get("equity_dd")),
        ("Transaction-Cost Sensitivity Sweep (0–20 bps)", img_paths.get("cost_sweep")),
        ("Monthly Return Heatmap", img_paths.get("heatmap")),
        ("Block-Bootstrap Monte Carlo Fan", img_paths.get("mc_fan")),
    ]:
        if fname and (out_dir / fname).exists():
            b64 = _img_to_b64(out_dir / fname)
            imgs_html += f'<div class="card"><h3>{title}</h3><img src="data:image/png;base64,{b64}"/></div>'

    diag_cards = ""
    for res in all_results:
        cm = res["analysis"]["confusion_matrix"]
        lag = res["analysis"]["prediction_lag"]
        diag_cards += (
            f"<div class='mini-card'>"
            f"<h4>{res.get('label', res['meta']['model'].upper())}</h4>"
            f"<p><b>Params:</b> {res['meta']['param_count']:,} | <b>95% CI Sharpe vs B&H:</b> {res['sharpe_diff_vs_bh_95ci']}</p>"
            f"<p><b>Confusion:</b> TP={cm['TP']} FP={cm['FP']} TN={cm['TN']} FN={cm['FN']} "
            f"(Prec {cm['precision_pct']}%, Rec {cm['recall_sensitivity_pct']}%)</p>"
            f"<p><b>Lag Check:</b> lag0 r={lag['corr_lag0_true_skill']} vs lag1 r={lag['corr_lag1_persistence']}</p>"
            f"</div>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>LSTM vs Simple RNN - Comparison Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }}
  h1, h2, h3 {{ color:#f8fafc; }}
  .banner {{ background:#1e293b; padding:18px 22px; border-radius:12px; border-left:5px solid #38bdf8; margin-bottom:20px; }}
  .card {{ background:#1e293b; padding:18px; border-radius:12px; margin-bottom:20px; box-shadow:0 4px 14px rgba(0,0,0,0.25); }}
  .card img {{ width:100%; border-radius:8px; background:#fff; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:14px; margin-bottom:20px; }}
  .mini-card {{ background:#1e293b; padding:14px; border-radius:10px; border:1px solid #334155; font-size:0.9rem; }}
  .kpi-table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
  .kpi-table th, .kpi-table td {{ padding:8px 10px; border-bottom:1px solid #334155; text-align:right; }}
  .kpi-table th {{ background:#0f172a; color:#38bdf8; }}
  .kpi-table td:first-child, .kpi-table th:first-child,
  .kpi-table td:nth-child(2), .kpi-table th:nth-child(2) {{ text-align:left; }}
  ul {{ margin:6px 0 0 18px; }}
</style>
</head>
<body>
  <div class="banner">
    <h1>LSTM vs Simple RNN - Long-Term & Intraday Comparison</h1>
    <p>Walk-forward causal evaluation | Identical costs & benchmarks | SHA256-verified backtest & metrics</p>
    <ul>{notes_html}</ul>
  </div>
  <div class="card">
    <h2>Comparison Summary</h2>
    {table_html}
  </div>
  <div class="grid">{diag_cards}</div>
  {imgs_html}
</body>
</html>"""

    out_html = out_dir / "dashboard.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html

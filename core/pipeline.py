import hashlib
import json
from pathlib import Path
from typing import Callable
import torch

from core import config
from core.data_longterm import load_longterm_dataset
from core.data_intraday import load_intraday_dataset
from core.train import select_device
from core.walkforward import run_walkforward
from core.backtest import simulate_exposure, run_benchmarks
from core.metrics import compute_metrics, compute_skill_diagnostics, sharpe_bootstrap_diff, format_inr

from analysis.gates_and_crashes import analyze_lstm_gates, analyze_crash_zones
from analysis.skill_and_lag import compute_confusion_metrics, compute_prediction_lag
from analysis.regimes_and_plots import compute_volatility_regimes
from analysis.robustness_and_html import run_cost_sensitivity_sweep


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_experiment(
    horizon: str,
    model_name: str,
    model_factory: Callable[[int], torch.nn.Module],
    collect_gates: bool = False,
    device_arg: str = "auto",
    n_seeds: int = config.DEFAULT_SEEDS,
    no_exog: bool = False,
    ticker: str = config.LT_DEFAULT_TICKER,
    interval: str = config.ID_DEFAULT_INTERVAL,
    period: str = config.ID_DEFAULT_PERIOD,
    author: str = "",
    smoke: bool = False,
) -> Path:
    device = select_device(device_arg)
    label = f"{model_name.upper()} ({'Long-Term' if horizon == 'longterm' else 'Intraday'})"
    print(f"[{label}] device={device}")

    out_dir = config.get_output_dir(horizon, ticker, smoke=smoke)
    if horizon == "longterm":
        df, feature_cols = load_longterm_dataset(ticker, out_dir, use_exog=not no_exog, smoke=smoke)
        periods_per_year = config.LT_PERIODS_PER_YEAR
        retrain_override = None
    elif horizon == "intraday":
        df, feature_cols, bars_per_day = load_intraday_dataset(ticker, interval, period, out_dir, smoke=smoke)
        periods_per_year = config.LT_PERIODS_PER_YEAR * bars_per_day
        retrain_override = None if smoke else config.ID_RETRAIN_EVERY_BARS.get(interval, 130)
    else:
        raise ValueError(f"Unknown horizon: {horizon}")

    oos_df, meta = run_walkforward(
        df=df,
        feature_cols=feature_cols,
        horizon=horizon,
        model_name=model_name,
        model_factory=model_factory,
        device=device,
        n_seeds=n_seeds,
        collect_gates=collect_gates,
        retrain_every_override=retrain_override,
        smoke=smoke,
    )

    eq_df, trades = simulate_exposure(oos_df["date"], oos_df["actual_next_ret"].values, oos_df["exposure"].values)
    strat_metrics = compute_metrics(
        eq_df, trades, oos_df["actual_next_ret"].values, oos_df["pred_ret"].values, oos_df["close"].values,
        periods_per_year=periods_per_year,
    )
    skill = compute_skill_diagnostics(oos_df["actual_next_ret"].values, oos_df["pred_ret"].values)

    avg_exp = float(eq_df["position"].mean())
    benches = run_benchmarks(oos_df, df["close"], avg_exp, periods_per_year=periods_per_year, horizon=horizon)
    bench_metrics = {
        bname: compute_metrics(
            bdf, btrades, oos_df["actual_next_ret"].values, oos_df["pred_ret"].values, oos_df["close"].values,
            periods_per_year=periods_per_year,
        )
        for bname, (bdf, btrades) in benches.items()
    }
    ci_lo, ci_hi = sharpe_bootstrap_diff(
        eq_df["strat_ret"].values, benches["buy_and_hold"][0]["strat_ret"].values,
        periods_per_year=periods_per_year,
    )

    gate_info = analyze_lstm_gates(oos_df) if collect_gates else {"available": False}
    crash_info = analyze_crash_zones(eq_df, benches["buy_and_hold"][0]) if horizon == "longterm" else {}
    confusion = compute_confusion_metrics(oos_df["actual_next_ret"].values, oos_df["pred_ret"].values)
    lag_diag = compute_prediction_lag(oos_df["actual_next_ret"].values, oos_df["pred_ret"].values)
    vol_regimes = compute_volatility_regimes(eq_df, oos_df["actual_next_ret"].values, periods_per_year=periods_per_year)
    cost_sweep = run_cost_sensitivity_sweep(
        oos_df["date"], oos_df["actual_next_ret"].values, oos_df["exposure"].values, periods_per_year=periods_per_year
    )

    core_dir = Path(__file__).resolve().parent
    results = {
        "label": label,
        "author": author or label,
        "horizon": horizon,
        "interval": "1d" if horizon == "longterm" else interval,
        "periods_per_year": periods_per_year,
        "smoke_test_synthetic_data": bool(smoke),
        "ticker": ticker,
        "hashes": {
            "backtest.py": _sha256(core_dir / "backtest.py"),
            "metrics.py": _sha256(core_dir / "metrics.py"),
        },
        "meta": meta,
        "skill": skill,
        "sharpe_diff_vs_bh_95ci": [ci_lo, ci_hi],
        "analysis": {
            "gates": gate_info,
            "crash_zones": crash_info,
            "confusion_matrix": confusion,
            "prediction_lag": lag_diag,
            "vol_regimes": vol_regimes,
            "cost_sweep": cost_sweep,
        },
        "metrics": {
            "strategy": strat_metrics,
            "benchmarks": bench_metrics,
        },
    }

    stem = f"{horizon}_{model_name}"
    with open(out_dir / f"results_{stem}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    eq_df[["date", "equity", "position", "strat_ret"]].to_csv(out_dir / f"equity_{stem}.csv", index=False)
    oos_df.to_csv(out_dir / f"oos_predictions_{stem}.csv", index=False)

    print(f"[{stem}] Sharpe={strat_metrics['Sharpe']} (95% CI vs B&H: [{ci_lo}, {ci_hi}]) | "
          f"Net Profit=INR {format_inr(strat_metrics['Net Profit (INR)'])}")
    print(f"[{stem}] Skill={skill} | LagCheck={lag_diag}")
    return out_dir

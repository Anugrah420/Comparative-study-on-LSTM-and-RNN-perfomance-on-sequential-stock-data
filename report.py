import argparse
import json
from pathlib import Path
import pandas as pd

from core import config
from analysis.regimes_and_plots import save_tearsheet_plots
from analysis.robustness_and_html import save_robustness_plots, build_html_report


def _load_horizon(horizon: str, ticker: str, smoke: bool, override_dir: str | None = None):
    out_dir = Path(override_dir) if override_dir else config.get_output_dir(horizon, ticker, smoke=smoke)
    rows, results, curves, hashes, dates = [], [], {}, {}, set()
    if not out_dir.exists():
        return rows, results, curves, [f"[{horizon}] folder missing: {out_dir}"]

    for m in ("lstm", "rnn", "rnn_matched"):
        res_p = out_dir / f"results_{horizon}_{m}.json"
        eq_p = out_dir / f"equity_{horizon}_{m}.csv"
        if not res_p.exists():
            continue
        data = json.loads(res_p.read_text(encoding="utf-8"))
        results.append(data)
        hashes[m] = data.get("hashes", {})
        meta = data["meta"]
        dates.add((meta["first_oos_date"], meta["last_oos_date"]))
        s = data["metrics"]["strategy"]
        rows.append({
            "Horizon": "Long-Term" if horizon == "longterm" else "Intraday",
            "Model": m.upper(),
            "Params": meta["param_count"],
            "Sharpe": s["Sharpe"],
            "Sortino": s["Sortino"],
            "CAGR (%)": s["CAGR (%)"],
            "MDD (%)": s["MDD (%)"],
            "Avg Exp (%)": s["Avg Exposure (%)"],
            "Trades": s["Total Trades"],
            "Dir Acc (%)": s["Directional Accuracy (%)"],
            "Pearson r": data["skill"]["pearson_r"],
        })
        if eq_p.exists():
            curves[m.upper()] = pd.read_csv(eq_p)

    notes = []
    if len(dates) == 1:
        notes.append(f"[{horizon.upper()}] OOS window verified identical: {next(iter(dates))}")
    elif len(dates) > 1:
        notes.append(f"[{horizon.upper()}] WARNING: OOS date mismatch {dates}")

    bt = {h.get("backtest.py") for h in hashes.values() if h.get("backtest.py")}
    mt = {h.get("metrics.py") for h in hashes.values() if h.get("metrics.py")}
    if len(hashes) >= 2:
        if len(bt) == 1 and len(mt) == 1:
            notes.append(f"[{horizon.upper()}] SHA256 hashes of backtest.py & metrics.py match.")
        else:
            notes.append(f"[{horizon.upper()}] WARNING: SHA256 hash mismatch across runs!")
    return rows, results, curves, notes


def main():
    p = argparse.ArgumentParser(description="Combine all experiment outputs into charts and an offline HTML report.")
    p.add_argument("--ticker", type=str, default=config.LT_DEFAULT_TICKER)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--longterm-dir", type=str, default=None)
    p.add_argument("--intraday-dir", type=str, default=None)
    args = p.parse_args()

    lt_rows, lt_res, lt_curves, lt_notes = _load_horizon("longterm", args.ticker, args.smoke, args.longterm_dir)
    id_rows, id_res, id_curves, id_notes = _load_horizon("intraday", args.ticker, args.smoke, args.intraday_dir)

    all_rows = lt_rows + id_rows
    all_res = lt_res + id_res
    if not all_rows:
        raise RuntimeError("No results_*.json files found. Run the model scripts first.")

    report_dir = Path("report_smoke" if args.smoke else "report")
    report_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(report_dir / "summary.csv", index=False)
    print("\n=== LSTM vs Simple RNN — Comparison Summary ===")
    print(summary_df.to_string(index=False))

    all_curves = {f"LT-{k}": v for k, v in lt_curves.items()}
    all_curves.update({f"ID-{k}": v for k, v in id_curves.items()})

    img_paths = {}
    img_paths.update(save_tearsheet_plots(lt_curves, id_curves, report_dir))
    img_paths.update(save_robustness_plots(all_res, all_curves, report_dir))

    html_path = build_html_report(summary_df, all_res, img_paths, lt_notes + id_notes, report_dir)
    print(f"\nReport ready -> {html_path.resolve()}")


if __name__ == "__main__":
    main()

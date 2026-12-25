# SPY LSTM vs Simple RNN — Walk-Forward Study (Long-Term & Intraday)

A controlled 2×2 walk-forward evaluation comparing **LSTM** and **Simple RNN** (plus a parameter-matched `hidden=64` Simple RNN control) across **Long-Term (16-year Daily)** and **Intraday (15-minute, Flat-EOD)** horizons on **SPY** (S&P 500 ETF), built as a 4-member collaborative project with strict causality checks, identical transaction costs, and rule-based benchmarks.

---
## Headline Findings

| Dimension | Key Finding | Supporting Evidence |
| :--- | :--- | :--- |
| **Long-Term Performance** | Neither neural network beats Buy & Hold or rule benchmarks | **LSTM:** Sharpe `0.803` (CAGR `10.17%`) · **RNN:** `0.760` (`8.90%`)<br>**Benchmarks:** Buy & Hold `0.847` (`13.81%`), SMA-200 `0.880`, 10% Vol Target `0.912`<br>*Both 95% block-bootstrap Sharpe-difference CIs straddle zero* |
| **Skill & Crash Protection** | No measurable predictive skill or market timing | **Forecast correlation:** $r = 0.0046$ (LSTM), $r = 0.0081$ (RNN)<br>**Directional accuracy:** `52.76%` & `51.59%` (below `55.1%` up-day base rate)<br>**Drawdown:** LSTM `-25.21%` ≈ passive `72.2%` constant exposure (`-25.24%`) vs. B&H `-33.72%` |
| **Exposure & Friction** | Gated recurrence stabilizes sizing and reduces cost drag | **Rebalances:** `146` (LSTM) vs. `810` (Simple RNN)<br>**0 → 20 bps ROI drag:** `-19.64 pp` (LSTM) vs. `-119.73 pp` (Simple RNN) |
| **Intraday (15m, 60d)** | Both models fail under microstructure noise | **Sharpe:** `-5.226` (LSTM) vs. `-3.071` (Simple RNN), both below exposure-matched passive baselines<br>*Higher-capacity LSTM overfit more severely during high-volatility bars* |


## Results Summary

### 1. Long-Term (Daily SPY — OOS: 2010-11-22 to 2026-11-18, 16 Folds, 3 Seeds)

| Strategy | Params | Sharpe | Sortino | CAGR (%) | Total ROI (%) | Net Profit (INR) | MDD (%) | Calmar | VaR95 (%) | Avg Exp (%) | Trades | Pearson $r$ | 95% CI vs B&H |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **LSTM (Long-Term)** | 15,106 | 0.803 | 0.959 | 10.17 | 369.29 | 3,69,294.26 | -25.21 | 0.403 | -1.21 | 72.20 | 146 | 0.0046 | `[-0.134, 0.042]` |
| **Simple RNN (Long-Term)** | 3,874 | 0.760 | 0.869 | 8.90 | 290.02 | 2,90,017.81 | -28.62 | 0.311 | -1.11 | 62.60 | 810 | 0.0081 | `[-0.228, 0.076]` |
| **Buy & Hold (100%)** | — | 0.847 | 1.041 | 13.81 | 688.40 | 6,88,398.33 | -33.72 | 0.410 | -1.62 | 100.00 | 1 | — | — |
| **Const-Exp B&H (72.2%)** | — | 0.847 | 1.041 | 10.11 | 365.23 | 3,65,229.10 | -25.24 | 0.401 | -1.17 | 72.20 | 1 | — | — |
| **Const-Exp B&H (62.6%)** | — | 0.847 | 1.041 | 8.81 | 284.54 | 2,84,535.82 | -22.15 | 0.398 | -1.02 | 62.60 | 1 | — | — |
| **SMA-200 Filter** | — | 0.880 | 1.023 | 9.91 | 351.83 | 3,51,830.22 | -20.68 | 0.479 | -1.26 | 85.01 | 79 | — | — |
| **10% Volatility Target** | — | 0.912 | 1.179 | 9.16 | 304.86 | 3,04,863.63 | -12.98 | 0.706 | -1.10 | 76.54 | 282 | — | — |

### 2. Intraday (15m SPY — OOS: 2026-11-09 to 2026-12-24, 7 Folds, 3 Seeds, Flat-EOD)

| Strategy | Params | Sharpe | Sortino | CAGR (%) | Total ROI (%) | Net Profit (INR) | MDD (%) | Calmar | VaR95 (%) | Avg Exp (%) | Trades | Pearson $r$ | 95% CI vs B&H |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **LSTM (Intraday 15m)** | 14,466 | -5.226 | -5.084 | -14.61 | -1.99 | -1,985.60 | -2.68 | -5.453 | -0.04 | 11.52 | 15 | -0.0823 | `[-5.688, 1.397]` |
| **Simple RNN (Intraday 15m)** | 3,714 | -3.071 | -3.790 | -4.27 | -0.55 | -552.95 | -0.93 | -4.575 | -0.02 | 7.78 | 7 | -0.0048 | `[-1.864, 1.180]` |
| **Buy & Hold (Flat-EOD)** | — | -2.719 | -3.662 | -34.01 | -5.14 | -5,140.54 | -10.92 | -3.113 | -0.28 | 100.00 | 1 | — | — |
| **Const-Exp B&H (11.5%)** | — | -2.719 | -3.662 | -4.57 | -0.59 | -592.21 | -1.31 | -3.484 | -0.03 | 11.52 | 1 | — | — |
| **Const-Exp B&H (7.8%)** | — | -2.719 | -3.662 | -3.10 | -0.40 | -399.67 | -0.89 | -3.500 | -0.02 | 7.78 | 1 | — | — |

### 3. Long-Term Out-of-Sample Crash Zones

| Crash Window | Buy & Hold (%) | LSTM Return (%) | LSTM Avg Exp (%) | Simple RNN Return (%) | RNN Avg Exp (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **2011 Euro Debt** | -10.52 | -8.47 | 81.9 | -9.88 | 82.0 |
| **2018 Q4 Selloff** | -14.55 | -11.44 | 75.5 | -9.75 | 80.9 |
| **2020 COVID Crash** | -22.03 | -14.03 | 68.3 | -16.90 | 84.7 |
| **2022 Bear Market** | -22.30 | -16.96 | 80.8 | -11.26 | 72.7 |

---

## Visual Tearsheet

> Open `report/dashboard.html` locally in any browser for the full interactive offline report.

### Equity Curves & Underwater Drawdowns
![Equity Curves and Underwater Drawdowns](report/equity%20and%20drawdown.png)

### Transaction-Cost Sensitivity Sweep (0–20 bps per side)
![Transaction-Cost Sensitivity Sweep](report/cost%20sensitivity.png)

### Long-Term Monthly Return Heatmap & Block-Bootstrap Monte Carlo Fan
![Monthly Returns Heatmap](report/monthly%20returns%20heatmap.png)
![Monte Carlo Bootstrap Fan](report/montecarlo%20fan.png)

---

## Key Diagnostics

* **LSTM Forget-Gate Placebo Test (`analysis/gates and crashes.py`):** Layer-0 forget-gate activations correlated more strongly with the 50-bar volatility placebo than with 200-bar volatility in both horizons (Long-Term: `-0.6558` vs. `-0.5273`; Intraday: `-0.5191` vs. `-0.2711`), indicating no 200-day regime memory.
* **Directional Confusion Matrix & Lag Check (`analysis/skill and lag.py`):** Both long-term models showed near-zero true lag-0 correlation (`0.0046` LSTM, `0.0081` RNN) alongside weak lag-1 persistence (`0.0049` LSTM, `0.0213` RNN).
* **Volatility Regime Slicing (`analysis/regimes and plots.py`):** Long-term models earned most of their Sharpe in low-volatility regimes (`1.525` LSTM, `1.447` RNN) vs. high-volatility regimes (`0.629` LSTM, `0.638` RNN); intraday LSTM losses concentrated heavily in high-volatility bars (Sharpe `-7.95`).
* **Cost Sensitivity & Bootstrap Fan (`analysis/robustness and html.py`):** Evaluated 0, 5, 10, and 20 bps per-side costs plus 1,000-iteration block-bootstrap Sharpe confidence intervals.

---

## Repository Structure

```text
.
├── lstm longterm.py              # Daily SPY — LSTM
├── rnn longterm.py               # Daily SPY — Simple RNN (supports --matched)
├── lstm intraday.py              # Intraday SPY — LSTM
├── rnn intraday.py               # Intraday SPY — Simple RNN (supports --matched)
├── report.py                     # Combines results into summary.csv, charts, and dashboard.html
├── requirements.txt
├── README.md
│
├── core/                         # Shared walk-forward, backtest, and metrics engine
│   ├── config.py                 # Locked hyperparameters, dates, crash windows, cost sweep
│   ├── data_longterm.py          # Daily SPY + macro exog (VIX, TNX, IRX, HYG, TLT, GLD) + causality check
│   ├── data_intraday.py          # Intraday OHLCV, VWAP, rel-vol, time-of-day, flat EOD + causality check
│   ├── train.py                  # Device selection, seeding, Huber + utility loss, early stopping
│   ├── walkforward.py            # Expanding-window folds, per-fold scaling, 3-seed ensemble
│   ├── backtest.py               # Exposure simulator, 10 pp rebalance band, 5 bps cost, 4 rule benchmarks
│   ├── metrics.py                # 15 KPIs, Indian INR formatting, Sharpe block-bootstrap
│   └── pipeline.py               # End-to-end experiment runner + SHA256 hash logging
│
├── models/                       # Shared neural architectures
│   ├── base.py                   # LayerNorm + Dropout + 2-output head (exposure + next-step return)
│   ├── lstm.py                   # 2-layer LSTM (forget-gate bias +1.0, layer-0 gate inspection)
│   └── rnn.py                    # 2-layer Simple RNN (hidden=32 or hidden=64 with --matched)
│
├── analysis/                     # Team-owned diagnostic & visualization modules
│   ├── gates and crashes.py      # LSTM forget-gate placebo test & OOS crash-zone slicing
│   ├── skill and lag.py          # Directional confusion matrix & lag-0 vs lag-1 persistence check
│   ├── regimes and plots.py      # Low/High-vol regime Sharpe, equity/drawdown & monthly heatmap
│   └── robustness and html.py    # 0–20 bps cost sweep, Monte Carlo fan & offline HTML dashboard
│
├── outputs_longterm_lstm_spy/    # Daily SPY cached data, results JSONs, equity & OOS prediction CSVs
├── outputs_intraday_spy/         # Intraday SPY cached data, results JSONs, equity & OOS prediction CSVs
└── report/                       # Final combined deliverables
    ├── dashboard.html
    ├── summary.csv
    ├── equity and drawdown.png
    ├── monthly returns heatmap.png
    ├── cost sensitivity.png
    └── montecarlo fan.png
```

---

## Methodology & Limitations

> **Design Principle:** All four experiments share locked hyperparameters, identical transaction costs, and a verified zero-look-ahead walk-forward pipeline so every performance difference isolates architecture and horizon.

| Category | Rule / Constraint | Specification & Details |
| :--- | :--- | :--- |
| **Causality & Targets** | Zero look-ahead & return-only targets | **Target:** Next-step returns (never raw price levels)<br>**Scaling:** Fit strictly inside each expanding training fold<br>**Verification:** Future-perturbation test asserts `max past feature diff = 0.0` |
| **Locked Hyperparameters** | Identical training & backtest settings | **Model:** Window `60` · Hidden `32` (`64` for `--matched`) · `2` layers · Dropout `0.3`<br>**Training:** Batch `64` · AdamW (`lr=3e-4`, `wd=1e-4`) · Huber + utility loss · Patience `10` · Grad clip `1.0` · `3` seeds/fold<br>**Backtest:** `10 pp` rebalance band · `0.05%` (`5 bps`) one-way cost · `INR 1,00,000` initial capital |
| **Capacity Confound** | LSTM has ~3.9× more parameters at equal width | **Long-Term:** `15,106` (LSTM) vs. `3,874` (Simple RNN)<br>**Intraday:** `14,466` (LSTM) vs. `3,714` (Simple RNN)<br>**Control:** `--matched` (`hidden=64`) Simple RNN outputs included to match parameter count |
| **Scope Limits** | Non-generalizable single-path study | **Coverage:** Single asset (`SPY`), single historical path, one recurrent model family<br>**2008 Crisis:** Inside initial training window (excluded from OOS crash claims)<br>**Intraday Windo


---

## Setup & Reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Long-Term (Daily SPY)
python "lstm longterm.py" --seeds 3 --device auto
python "rnn longterm.py" --seeds 3 --device auto
python "rnn longterm.py" --matched --seeds 3 --device auto

# Intraday (15m SPY, 60d)
python "lstm intraday.py" --interval 15m --period 60d --seeds 3 --device auto
python "rnn intraday.py" --interval 15m --period 60d --seeds 3 --device auto
python "rnn intraday.py" --matched --interval 15m --period 60d --seeds 3 --device auto

# Build combined report & offline HTML dashboard
python report.py
```

### Verification Hashes (SHA256)
* `core/backtest.py`: `74c1dd985176b8ca843a6ba83c6cb43ad9f90c0d7f294efe53080313f706e23c`
* `core/metrics.py`: `285b30e69d9a490fc3ae9f1e8a228fe15fd9bae53d67d75645275a1cd9fd6162`

---
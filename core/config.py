from pathlib import Path

# ---------------------------------------------------------------------------
# Long-Term (Daily) — Locked constants for strict A/B comparability
# ---------------------------------------------------------------------------
LT_DEFAULT_TICKER = "SPY"
EXOG_TICKERS = {
    "vix": "^VIX",
    "tnx": "^TNX",
    "irx": "^IRX",
    "hyg": "HYG",
    "tlt": "TLT",
    "gld": "GLD",
}
LT_DATA_START = "2007-11-21"
LT_DATA_END = "2026-11-19"
LT_FIRST_OOS_DATE = "2010-11-22"
LT_RETRAIN_EVERY = 252
LT_PERIODS_PER_YEAR = 252

# Strictly out-of-sample crash windows
CRASH_WINDOWS = {
    "2011 Euro Debt": ("2011-05-01", "2011-10-15"),
    "2018 Q4 Selloff": ("2018-09-20", "2018-12-26"),
    "2020 COVID Crash": ("2020-02-19", "2020-03-25"),
    "2022 Bear Market": ("2022-01-03", "2022-10-14"),
}

# ---------------------------------------------------------------------------
# Intraday (5m / 15m / 60m) — Flat EOD, strictly causal session features
# ---------------------------------------------------------------------------
ID_DEFAULT_TICKER = "SPY"
ID_DEFAULT_INTERVAL = "15m"
ID_DEFAULT_PERIOD = "60d"
ID_BARS_PER_DAY = {"5m": 78, "15m": 26, "30m": 13, "60m": 7}
ID_INIT_TRAIN_FRAC = 0.45
ID_RETRAIN_EVERY_BARS = {"5m": 390, "15m": 130, "30m": 65, "60m": 35}

# ---------------------------------------------------------------------------
# Shared Model & Training Hyperparameters
# ---------------------------------------------------------------------------
WINDOW = 60
HIDDEN_SIZE = 32
RNN_MATCHED_HIDDEN = 64
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 64
LR = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 80
PATIENCE = 10
GRAD_CLIP = 1.0
VAL_FRACTION = 0.15
BASE_SEED = 42
DEFAULT_SEEDS = 3
HUBER_DELTA = 0.02
UTILITY_WEIGHT = 0.5
EXPOSURE_COST_PENALTY = 0.0005

# ---------------------------------------------------------------------------
# Backtest, Cost Sweep & Bootstrap Settings
# ---------------------------------------------------------------------------
INITIAL_CAPITAL = 100_000.0        # INR
COST_PER_SIDE = 0.0005             # 5 bps (0.05%) per side
COST_SWEEP_BPS = [0, 5, 10, 20]    # Transaction-cost sensitivity sweep
REBALANCE_BAND = 0.10              # 10 percentage points
VOL_TARGET = 0.10                  # 10% annualized vol target
BOOTSTRAP_BLOCK = 21
BOOTSTRAP_ITERS = 1000


def get_output_dir(horizon: str, ticker: str, smoke: bool = False) -> Path:
    if smoke:
        return Path(f"outputs_smoke_{horizon}")
    safe = ticker.replace("^", "").replace("=", "").lower()
    if horizon == "longterm" and safe == "spy":
        return Path("outputs_longterm_lstm_spy")
    return Path(f"outputs_{horizon}_{safe}")

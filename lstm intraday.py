import argparse
from core import config
from core.pipeline import run_experiment
from models.lstm import LSTMNet

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run Intraday LSTM experiment")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seeds", type=int, default=config.DEFAULT_SEEDS)
    p.add_argument("--ticker", type=str, default=config.ID_DEFAULT_TICKER)
    p.add_argument("--interval", choices=["5m", "15m", "30m", "60m"], default=config.ID_DEFAULT_INTERVAL)
    p.add_argument("--period", type=str, default=config.ID_DEFAULT_PERIOD)
    p.add_argument("--author", type=str, default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    run_experiment(
        horizon="intraday",
        model_name="lstm",
        model_factory=lambda in_sz: LSTMNet(in_sz, config.HIDDEN_SIZE, config.NUM_LAYERS, config.DROPOUT),
        collect_gates=True,
        device_arg=args.device,
        n_seeds=args.seeds,
        ticker=args.ticker,
        interval=args.interval,
        period=args.period,
        author=args.author,
        smoke=args.smoke,
    )

import argparse
from core import config
from core.pipeline import run_experiment
from models.lstm import LSTMNet

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run Long-Term (Daily) LSTM experiment")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seeds", type=int, default=config.DEFAULT_SEEDS)
    p.add_argument("--no-exog", action="store_true")
    p.add_argument("--ticker", type=str, default=config.LT_DEFAULT_TICKER)
    p.add_argument("--author", type=str, default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    run_experiment(
        horizon="longterm",
        model_name="lstm",
        model_factory=lambda in_sz: LSTMNet(in_sz, config.HIDDEN_SIZE, config.NUM_LAYERS, config.DROPOUT),
        collect_gates=True,
        device_arg=args.device,
        n_seeds=args.seeds,
        no_exog=args.no_exog,
        ticker=args.ticker,
        author=args.author,
        smoke=args.smoke,
    )

import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from typing import Tuple, List

from core import config


def _download_close(ticker: str, start: str, end_exclusive: str, cache_path: Path) -> pd.Series:
    if cache_path.exists():
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        col = "Close" if "Close" in df.columns else df.columns[0]
        return pd.to_numeric(df[col], errors="coerce").dropna()

    df = yf.download(ticker, start=start, end=end_exclusive, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"Failed to download daily data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close"]].dropna()
    df.to_csv(cache_path)
    return df["Close"]


def generate_synthetic_longterm(n_days: int = 1200, seed: int = 42) -> Tuple[pd.DataFrame, List[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2018-01-01", periods=n_days)
    rets = rng.normal(0.0004, 0.011, size=n_days)
    s = pd.Series(100.0 * np.exp(np.cumsum(rets)), index=dates)
    df = pd.DataFrame({"close": s})
    df["ret"] = s.pct_change()
    df["ret_5d"] = s.pct_change(5)
    df["ret_20d"] = s.pct_change(20)
    df["vol_20d"] = df["ret"].rolling(20).std() * np.sqrt(252)
    df["vol_60d"] = df["ret"].rolling(60).std() * np.sqrt(252)
    df["sma_ratio_50"] = s / s.rolling(50).mean() - 1.0
    df["sma_ratio_200"] = s / s.rolling(200).mean() - 1.0
    df["next_ret"] = df["ret"].shift(-1)
    df = df.dropna()
    return df, ["ret", "ret_5d", "ret_20d", "vol_20d", "vol_60d", "sma_ratio_50", "sma_ratio_200"]


def build_longterm_features(price: pd.Series, exog: dict, use_exog: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.DataFrame(index=price.index)
    df["close"] = price.astype(float)
    df["ret"] = df["close"].pct_change()
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_20d"] = df["close"].pct_change(20)
    df["ret_60d"] = df["close"].pct_change(60)
    df["vol_20d"] = df["ret"].rolling(20).std() * np.sqrt(252)
    df["vol_60d"] = df["ret"].rolling(60).std() * np.sqrt(252)
    df["sma_ratio_50"] = df["close"] / df["close"].rolling(50).mean() - 1.0
    df["sma_ratio_200"] = df["close"] / df["close"].rolling(200).mean() - 1.0

    # Strictly causal 14-day RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + gain / loss))) / 100.0 - 0.5

    # Strictly causal MACD histogram proxy (12/26/9 EMA)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / df["close"]
    df["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    feature_cols = [
        "ret", "ret_5d", "ret_20d", "ret_60d",
        "vol_20d", "vol_60d", "sma_ratio_50", "sma_ratio_200",
        "rsi_14", "macd_hist",
    ]

    if use_exog and exog:
        for name, series in exog.items():
            aligned = series.reindex(df.index).ffill()
            if name in ("vix", "tnx", "irx"):
                col = f"{name}_chg_5d"
                df[col] = aligned.diff(5) / 100.0
            else:
                col = f"{name}_ret_5d"
                df[col] = aligned.pct_change(5)
            feature_cols.append(col)
        if "tnx" in exog and "irx" in exog:
            tnx = exog["tnx"].reindex(df.index).ffill()
            irx = exog["irx"].reindex(df.index).ffill()
            df["yield_spread"] = (tnx - irx) / 100.0
            feature_cols.append("yield_spread")

    df["next_ret"] = df["ret"].shift(-1)
    df = df.dropna()
    return df, feature_cols


def assert_causality_longterm(price: pd.Series, exog: dict, use_exog: bool = True) -> None:
    if len(price) < 400:
        return
    df_orig, feat_cols = build_longterm_features(price, exog, use_exog=use_exog)
    cut = int(len(price) * 0.7)
    price_mod = price.copy()
    price_mod.iloc[cut:] = price_mod.iloc[cut:] * 1.50
    df_mod, _ = build_longterm_features(price_mod, exog, use_exog=use_exog)
    check_date = price.index[cut - 1]
    common = df_orig.index.intersection(df_mod.index)
    past_idx = common[common <= check_date]
    diff = (df_orig.loc[past_idx, feat_cols] - df_mod.loc[past_idx, feat_cols]).abs().max().max()
    assert diff < 1e-12, f"Long-term causality violation! max diff = {diff}"
    print("[data:longterm] causality assertion passed (max past feature diff = 0.0)")


def load_longterm_dataset(ticker: str, out_dir: Path, use_exog: bool = True, smoke: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        print("[data:longterm] --smoke mode: synthetic daily data (plumbing test only)")
        return generate_synthetic_longterm()

    end_excl = (pd.Timestamp(config.LT_DATA_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw_name = "spy_raw.csv" if ticker.upper() == "SPY" else f"{ticker.replace('^', '').lower()}_raw.csv"
    price = _download_close(ticker, config.LT_DATA_START, end_excl, out_dir / raw_name)

    exog = {}
    if use_exog:
        for name, sym in config.EXOG_TICKERS.items():
            try:
                exog[name] = _download_close(sym, config.LT_DATA_START, end_excl, out_dir / f"exog_{name}.csv")
            except Exception as exc:
                print(f"[data:longterm] warning: skipping exog {name} ({sym}): {exc}")

    assert_causality_longterm(price, exog, use_exog=use_exog)
    df, feature_cols = build_longterm_features(price, exog, use_exog=use_exog)
    df = df.loc[df.index <= pd.Timestamp(config.LT_DATA_END)]
    print(f"[data:longterm] loaded {ticker}: {len(df)} rows, {len(feature_cols)} features "
          f"({df.index[0].date()} to {df.index[-1].date()})")
    return df, feature_cols

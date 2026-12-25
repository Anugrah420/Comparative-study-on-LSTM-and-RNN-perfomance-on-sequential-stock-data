import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from typing import Tuple, List

from core import config


def _download_intraday_ohlcv(ticker: str, interval: str, period: str, cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_csv(cache_path, index_col=0, parse_dates=False)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert('America/New_York')
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.dropna()

    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"Failed to download intraday data for {ticker} ({interval}, {period})")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[cols].dropna()
    df.to_csv(cache_path)
    return df


def generate_synthetic_intraday(n_days: int = 35, bars_per_day: int = 26, seed: int = 123) -> Tuple[pd.DataFrame, List[str]]:
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range(start="2026-09-01", periods=n_days):
        idx.extend(pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=bars_per_day, freq="15min"))
    idx = pd.DatetimeIndex(idx)
    n = len(idx)
    rets = rng.normal(0.00003, 0.0025, size=n)
    close = 500.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.001, size=n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.001, size=n)))
    op = close * (1.0 + rng.normal(0.0, 0.0008, size=n))
    vol = rng.integers(100_000, 1_500_000, size=n).astype(float)
    raw = pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)
    return build_intraday_features(raw, bars_per_day=bars_per_day)


def build_intraday_features(ohlcv: pd.DataFrame, bars_per_day: int = 26) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.DataFrame(index=ohlcv.index)
    close = ohlcv["Close"].astype(float)
    high = ohlcv["High"].astype(float)
    low = ohlcv["Low"].astype(float)
    vol = ohlcv["Volume"].astype(float).replace(0, np.nan)

    df["close"] = close
    df["ret"] = close.pct_change()
    df["ret_4b"] = close.pct_change(4)
    df["ret_12b"] = close.pct_change(12)
    df["hl_range"] = (high - low) / close.replace(0, np.nan)
    df["vol_12b"] = df["ret"].rolling(12).std() * np.sqrt(252 * bars_per_day)
    df["ema_ratio_10"] = close / close.ewm(span=10, adjust=False).mean() - 1.0
    df["ema_ratio_30"] = close / close.ewm(span=30, adjust=False).mean() - 1.0

    # Strictly causal RSI (14 bars)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + gain / loss))) / 100.0 - 0.5

    # Causal intraday session VWAP ratio
    day_key = df.index.normalize()
    typical = (high + low + close) / 3.0
    pv_cum = (typical * vol.fillna(0.0)).groupby(day_key).cumsum()
    v_cum = vol.fillna(0.0).groupby(day_key).cumsum().replace(0, np.nan)
    df["vwap_ratio"] = close / (pv_cum / v_cum) - 1.0

    # Relative volume & cyclical time-of-day
    df["vol_rel_20"] = (vol / vol.rolling(20).mean()) - 1.0
    mins = df.index.hour * 60 + df.index.minute
    df["tod_sin"] = np.sin(2.0 * np.pi * mins / 1440.0)
    df["tod_cos"] = np.cos(2.0 * np.pi * mins / 1440.0)

    feature_cols = [
        "ret", "ret_4b", "ret_12b", "hl_range", "vol_12b",
        "ema_ratio_10", "ema_ratio_30", "rsi_14",
        "vwap_ratio", "vol_rel_20", "tod_sin", "tod_cos",
    ]

    # Flat EOD convention: zero out overnight return across day boundaries
    same_day_next = (pd.Series(day_key, index=df.index).shift(-1) == pd.Series(day_key, index=df.index))
    df["next_ret"] = np.where(same_day_next, df["ret"].shift(-1), 0.0)
    df = df.dropna()
    return df, feature_cols


def assert_causality_intraday(ohlcv: pd.DataFrame, bars_per_day: int = 26) -> None:
    if len(ohlcv) < 150:
        return
    df_orig, feat_cols = build_intraday_features(ohlcv, bars_per_day=bars_per_day)
    cut = int(len(ohlcv) * 0.7)
    mod = ohlcv.copy()
    for col in ("Close", "High", "Low"):
        mod.iloc[cut:, mod.columns.get_loc(col)] *= 1.50
    df_mod, _ = build_intraday_features(mod, bars_per_day=bars_per_day)
    check_ts = ohlcv.index[cut - 1]
    common = df_orig.index.intersection(df_mod.index)
    past_idx = common[common <= check_ts]
    diff = (df_orig.loc[past_idx, feat_cols] - df_mod.loc[past_idx, feat_cols]).abs().max().max()
    assert diff < 1e-12, f"Intraday causality violation! max diff = {diff}"
    print("[data:intraday] causality assertion passed (max past feature diff = 0.0)")


def load_intraday_dataset(ticker: str, interval: str, period: str, out_dir: Path, smoke: bool = False) -> Tuple[pd.DataFrame, List[str], int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bars_per_day = config.ID_BARS_PER_DAY.get(interval, 26)
    if smoke:
        print("[data:intraday] --smoke mode: synthetic intraday data (plumbing test only)")
        df, cols = generate_synthetic_intraday(bars_per_day=bars_per_day)
        return df, cols, bars_per_day

    safe = ticker.replace("^", "").replace("=", "").lower()
    cache_path = out_dir / f"{safe}_{interval}_{period}_intraday_raw.csv"
    ohlcv = _download_intraday_ohlcv(ticker, interval, period, cache_path)
    assert_causality_intraday(ohlcv, bars_per_day=bars_per_day)
    df, cols = build_intraday_features(ohlcv, bars_per_day=bars_per_day)
    print(f"[data:intraday] loaded {ticker} ({interval}, {period}): {len(df)} bars, {len(cols)} features "
          f"({df.index[0]} to {df.index[-1]})")
    return df, cols, bars_per_day

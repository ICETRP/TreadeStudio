"""Technical indicators on a daily OHLCV frame (pure pandas, no TA library needed)."""
import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["sma20"] = c.rolling(20).mean()
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    d["ema21"] = c.ewm(span=21, adjust=False).mean()

    prev_close = c.shift(1)
    tr = pd.concat([h - l, (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    # prior highs/lows exclude today, so "breaking out" means today beat them
    d["hi20_prev"] = h.rolling(20).max().shift(1)
    d["hi50_prev"] = h.rolling(50).max().shift(1)
    d["hi252"] = h.rolling(252, min_periods=120).max()
    d["lo252"] = l.rolling(252, min_periods=120).min()
    d["lo5"] = l.rolling(5).min()
    d["lo10"] = l.rolling(10).min()

    d["vol20"] = v.rolling(20).mean()
    d["rel_vol"] = v / d["vol20"]
    std20 = c.rolling(20).std()
    d["bb_width"] = (4 * std20) / d["sma20"]
    d["bb_width_rank"] = d["bb_width"].rolling(120, min_periods=60).rank(pct=True)

    for n, col in ((5, "ret5"), (21, "ret21"), (63, "ret63"), (126, "ret126")):
        d[col] = c.pct_change(n) * 100
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    d["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    return d

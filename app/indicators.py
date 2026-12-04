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

    # ---- extras for the book strategies (Minervini, O'Neil, Darvas, Weinstein, Turtles, Raschke, Connors) ----
    d["sma5"] = c.rolling(5).mean()
    d["sma150"] = c.rolling(150).mean()                       # ~30-week average
    d["sma150_up"] = d["sma150"] > d["sma150"].shift(20)       # rising over ~1 month
    d["sma200_up"] = d["sma200"] > d["sma200"].shift(21)
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["atr_prev20"] = d["atr"].shift(20)
    g2 = delta.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    l2 = (-delta.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    d["rsi2"] = 100 - 100 / (1 + g2 / l2.replace(0, np.nan))
    up_move, down_move = h.diff(), -l.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_w = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["plus_di"] = 100 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_w
    d["minus_di"] = 100 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_w
    dx = 100 * (d["plus_di"] - d["minus_di"]).abs() / (d["plus_di"] + d["minus_di"]).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    d["hi10_prev"] = h.rolling(10).max().shift(1)
    d["hi10_age"] = h.shift(1).rolling(10).apply(lambda x: 9 - x.argmax(), raw=True)  # bars since the box top
    d["lo10_prev"] = l.rolling(10).min().shift(1)
    d["hi15_prev"] = h.rolling(15).max().shift(1)
    d["hi35_prev"] = h.rolling(35).max().shift(1)
    d["lo35_prev"] = l.rolling(35).min().shift(1)
    d["hi55_prev"] = h.rolling(55).max().shift(1)
    d["lo20_prev"] = l.rolling(20).min().shift(1)
    d["below150_recent"] = (c < d["sma150"]).astype(float).rolling(60).max().shift(10)  # was below the 30-wk avg lately
    # 32-bit floats: ~7 significant digits is plenty for prices and halves memory (matters on a 512 MB server)
    return d.astype("float32")

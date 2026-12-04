"""Chart payload: candles + EMA20/50, SMA200, Bollinger, Fibonacci, resistance, projection cone, verdict,
plus this app's own levels (setup entry/stop/targets, watchlist position). Same look as Claude_Algo's chart."""
import json

import numpy as np
import pandas as pd
import yfinance as yf

from . import config, data

# range -> (yahoo interval for intraday or None for the cached daily data, bars shown)
RANGES = {
    "1d": ("5m", None), "5d": ("15m", None),
    "1m": (None, 21), "3m": (None, 63), "6m": (None, 126), "1y": (None, 252), "2y": (None, 504),
}
DEFAULT_RANGE = "1y"
FIB_WINDOW = 90
PROJECTION_DAYS = 21          # ~1 trading month ahead on daily ranges
PROJECTION_BARS_INTRADAY = 20


def _fetch_intraday(ticker: str, rng: str, interval: str) -> pd.DataFrame:
    df = yf.download(ticker, period=rng, interval=interval, prepost=False, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No intraday data for {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    # show New York wall-clock time on the axis (the chart library displays timestamps as UTC)
    idx = df.index.tz_convert(data._NY) if df.index.tz is not None else df.index
    df.index = idx.tz_localize(None)
    return df


def _t(idx, intraday: bool):
    return int(pd.Timestamp(idx).tz_localize("UTC").timestamp()) if intraday else pd.Timestamp(idx).strftime("%Y-%m-%d")


def _line(df: pd.DataFrame, col: str, intraday: bool) -> list[dict]:
    return [{"time": _t(i, intraday), "value": round(float(v), 4)} for i, v in df[col].items() if pd.notna(v)]


def _verdict(disp: pd.DataFrame, last_close: float, resistance: float | None, intraday: bool) -> dict:
    """Mechanical read of the indicators on the chart (same rules as Claude_Algo). Not advice."""
    score, notes = 0, []
    unit = "bars" if intraday else "sessions"
    e20, e50 = float(disp["ema20"].iloc[-1]), float(disp["ema50"].iloc[-1])
    if last_close > e20 > e50:
        score += 1
        notes.append("Uptrend: price is above both EMA20 and EMA50.")
    elif last_close < e20 < e50:
        score -= 1
        notes.append("Downtrend: price is below both EMA20 and EMA50.")
    else:
        notes.append("No clear trend: EMA20/EMA50 are mixed.")
    if len(disp) > 10:
        mom = (last_close / float(disp["Close"].iloc[-11]) - 1) * 100
        if mom > 3:
            score += 1
            notes.append(f"Positive momentum: up {mom:.1f}% over the last 10 {unit}.")
        elif mom < -3:
            score -= 1
            notes.append(f"Negative momentum: down {abs(mom):.1f}% over the last 10 {unit}.")
        else:
            notes.append(f"Flat momentum: {mom:+.1f}% over the last 10 {unit}.")
    if last_close >= float(disp["bb_upper"].iloc[-1]):
        notes.append("At/above the upper Bollinger Band: extended, chasing here is higher risk.")
    elif last_close <= float(disp["bb_lower"].iloc[-1]):
        notes.append("At/below the lower Bollinger Band: stretched to the downside.")
    if resistance:
        dist = (resistance - last_close) / resistance * 100
        if 0 <= dist <= 5:
            score += 1
            notes.append(f"Within {dist:.1f}% of resistance ({resistance}): watch for a breakout.")
        elif dist < 0:
            notes.append(f"Trading above its recent resistance ({resistance}).")
    action = "BUY" if score >= 2 else "SELL" if score <= -2 else "HOLD"
    return {"action": action, "score": score, "notes": notes}


def _app_levels(ticker: str) -> dict:
    """This ticker's best setup in the latest scan, and its watchlist position, if any."""
    out = {}
    scan_file = config.DATA_DIR / "scan.json"
    if scan_file.exists():
        scan = json.loads(scan_file.read_text(encoding="utf-8"))
        setups = [s for s in scan.get("setups", []) if s["ticker"] == ticker]
        if setups:
            s = setups[0]  # already sorted best grade first
            out["setup"] = {k: s.get(k) for k in ("strategy", "status", "grade", "odds", "entry", "stop", "t1", "t2", "exit_rule",
                                                   "risk_pct", "segment", "name", "sector")}
            out["setup"]["strategy_label"] = scan["strategies"][s["strategy"]]["label"]
    wl_file = config.DATA_DIR / "watchlist.json"
    if wl_file.exists():
        pos = next((p for p in json.loads(wl_file.read_text(encoding="utf-8")) if p["ticker"] == ticker), None)
        if pos:
            out["position"] = pos
    return out


def chart_payload(ticker: str, rng: str = DEFAULT_RANGE) -> dict:
    if rng not in RANGES:
        raise ValueError(f"Unknown range '{rng}'")
    interval, bars = RANGES[rng]
    intraday = interval is not None
    if intraday:
        df = _fetch_intraday(ticker, rng, interval)
    else:
        raw = data.download_prices([ticker])     # 2 years, cached for the day
        if ticker not in raw:
            raise ValueError(f"No price data for {ticker}.")
        df = raw[ticker].copy()
    if len(df) < 25:
        raise ValueError(f"Not enough history for {ticker} to draw a chart.")

    c, h, l = df["Close"], df["High"], df["Low"]
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["sma200"] = c.rolling(200).mean()
    mid, std = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_upper"], df["bb_lower"] = mid + 2 * std, mid - 2 * std
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["resistance"] = h.shift(1).rolling(50, min_periods=20).max()

    # indicators are computed on the full history, then only the chosen range is displayed
    disp = df.dropna(subset=["bb_upper", "atr"])
    disp = disp.tail(bars) if bars else disp
    if disp.empty:
        raise ValueError(f"Not enough history for {ticker} to compute indicators.")

    fib_src = disp.tail(FIB_WINDOW)
    hi, lo = float(fib_src["High"].max()), float(fib_src["Low"].min())
    uptrend = fib_src["High"].values.argmax() > fib_src["Low"].values.argmin()
    fibs = [{"level": lv, "price": round(hi - (hi - lo) * lv if uptrend else lo + (hi - lo) * lv, 4)}
            for lv in (0.382, 0.5, 0.618)]

    last = disp.iloc[-1]
    last_close, last_atr = float(last["Close"]), float(last["atr"])
    resistance = round(float(last["resistance"]), 4) if pd.notna(last["resistance"]) else None

    # trend-drift projection with an ATR cone that widens with sqrt(time); a visual guide, not a forecast
    e20 = disp["ema20"]
    drift = float((e20.iloc[-1] - e20.iloc[-6]) / 5) if len(e20) >= 6 else 0.0
    if intraday:
        step = disp.index[-1] - disp.index[-2]
        future = [disp.index[-1] + step * k for k in range(1, PROJECTION_BARS_INTRADAY + 1)]
    else:
        future = list(pd.bdate_range(disp.index[-1] + pd.Timedelta(days=1), periods=PROJECTION_DAYS))
    projection = []
    for k, dt in enumerate(future, start=1):
        m, spread = last_close + drift * k, last_atr * np.sqrt(k)
        projection.append({"time": _t(dt, intraday), "mid": round(m, 4), "upper": round(m + spread, 4),
                           "lower": round(m - spread, 4)})

    candles = [{"time": _t(i, intraday), "open": round(float(r.Open), 4), "high": round(float(r.High), 4),
                "low": round(float(r.Low), 4), "close": round(float(r.Close), 4), "volume": float(r.Volume)}
               for i, r in disp.iterrows()]
    first, last_c = disp["Close"].iloc[0], disp["Close"].iloc[-1]
    return {
        "ticker": ticker, "range": rng, "interval": interval or "1d", "intraday": intraday,
        "candles": candles,
        "ema20": _line(disp, "ema20", intraday), "ema50": _line(disp, "ema50", intraday),
        "sma200": [] if intraday else _line(disp, "sma200", intraday),
        "bb_upper": _line(disp, "bb_upper", intraday), "bb_lower": _line(disp, "bb_lower", intraday),
        "fib_levels": fibs, "fib_direction": "up" if uptrend else "down",
        "resistance": resistance, "last_close": round(last_close, 4), "atr": round(last_atr, 4),
        "range_change_pct": round((last_c / first - 1) * 100, 2),
        "range_high": round(float(disp["High"].max()), 4), "range_low": round(float(disp["Low"].min()), 4),
        "projection": projection, "verdict": _verdict(disp, last_close, resistance, intraday),
        **_app_levels(ticker),
    }

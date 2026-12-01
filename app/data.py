"""Universe (all US stocks from Nasdaq's screener) -> cap segments -> daily prices from Yahoo, cached per day."""
import json
import pickle
import re
from datetime import date

import pandas as pd
import requests
import yfinance as yf

from . import config

NASDAQ_URL = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&download=true"
BENCHMARKS = ["SPY", "QQQ", "MDY", "IWM", "^VIX"]
SEGMENTS = ["large", "mid", "small", "penny"]
SEGMENT_LABELS = {"large": "Large cap", "mid": "Mid cap", "small": "Small cap", "penny": "Penny"}
_SKIP_NAME = re.compile(r"warrant|\bunits?\b|\brights?\b|preferred|depositary shares|notes due|acquisition corp", re.I)


def _num(v) -> float:
    try:
        return float(str(v).replace("$", "").replace(",", "").replace("%", "") or 0)
    except ValueError:
        return 0.0


def load_universe(force: bool = False) -> pd.DataFrame:
    cache = config.DATA_DIR / f"universe_{date.today():%Y%m%d}.json"
    if cache.exists() and not force:
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        r = requests.get(NASDAQ_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                                                          "Accept": "application/json"})
        r.raise_for_status()
        rows = r.json()["data"]["rows"]
        cache.write_text(json.dumps(rows), encoding="utf-8")
    df = pd.DataFrame(rows)
    df = pd.DataFrame({
        "ticker": df["symbol"].str.strip().str.replace("/", "-", regex=False),
        "name": df["name"].str.strip(),
        "price": df["lastsale"].map(_num),
        "volume": df["volume"].map(_num),
        "market_cap": df["marketCap"].map(_num),
        "sector": df["sector"].fillna("").replace("", "Other"),
        "industry": df["industry"].fillna(""),
    })
    df = df[df["ticker"].str.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?") & ~df["name"].str.contains(_SKIP_NAME)]
    df = df[(df["price"] > 0) & (df["volume"] > 0)].copy()
    df["dollar_volume"] = df["price"] * df["volume"]
    return df.reset_index(drop=True)


def segment_universe(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Most liquid names per cap segment. Penny = price under $5 with real liquidity (any cap below mid)."""
    c = config
    penny = df[(df["price"] < c.PENNY_PRICE_MAX) & (df["price"] >= c.PENNY_PRICE_MIN)
               & (df["dollar_volume"] >= c.PENNY_MIN_DOLLAR_VOLUME) & (df["market_cap"] < c.MID_CAP_MIN)]
    priced = df[df["price"] >= c.PENNY_PRICE_MAX]
    segs = {
        "large": priced[priced["market_cap"] >= c.LARGE_CAP_MIN].nlargest(c.SCAN_LARGE, "market_cap"),
        "mid": priced[priced["market_cap"].between(c.MID_CAP_MIN, c.LARGE_CAP_MIN)].nlargest(c.SCAN_MID, "dollar_volume"),
        "small": priced[priced["market_cap"].between(c.SMALL_CAP_MIN, c.MID_CAP_MIN)].nlargest(c.SCAN_SMALL, "dollar_volume"),
        "penny": penny.nlargest(c.SCAN_PENNY, "dollar_volume"),
    }
    for k, v in segs.items():
        segs[k] = v.assign(segment=k).reset_index(drop=True)
    return segs


def _split(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if len(d) >= 60:
            out[t] = d
    return out


def download_prices(tickers: list[str], period: str = "2y", force: bool = False) -> dict[str, pd.DataFrame]:
    """Daily OHLCV for many tickers in a few batched Yahoo calls; cached for the day."""
    cache = config.DATA_DIR / f"prices_{date.today():%Y%m%d}.pkl"
    have: dict[str, pd.DataFrame] = {}
    if cache.exists() and not force:
        have = pickle.loads(cache.read_bytes())
    missing = [t for t in dict.fromkeys(tickers) if t not in have]
    for i in range(0, len(missing), 200):
        batch = missing[i:i + 200]
        raw = yf.download(batch, period=period, interval="1d", group_by="ticker", auto_adjust=True,
                          threads=True, progress=False)
        have.update(_split(raw, batch))
    if missing:
        cache.write_bytes(pickle.dumps(have))
        for old in config.DATA_DIR.glob("prices_*.pkl"):  # keep only today's cache
            if old != cache:
                old.unlink(missing_ok=True)
    return have


def recent_news(ticker: str, limit: int = 6) -> list[str]:
    """Headlines for AI context (best effort; Yahoo's news format changes from time to time)."""
    try:
        items = yf.Ticker(ticker).news or []
    except Exception:
        return []
    out = []
    for it in items[:limit]:
        c = it.get("content", it)
        title = c.get("title")
        if title:
            out.append(title)
    return out

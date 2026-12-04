"""Universe (all US stocks from Nasdaq's screener) -> cap segments -> daily prices from Yahoo, cached per day."""
import json
import pickle
import re
from datetime import date, datetime

import pandas as pd
import requests
import yfinance as yf

from . import config

NASDAQ_URL = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&download=true"
BENCHMARKS = ["SPY", "QQQ", "MDY", "IWM", "^VIX"]
SEGMENTS = ["large", "mid", "small", "penny"]
SEGMENT_LABELS = {"large": "Large cap", "mid": "Mid cap", "small": "Small cap", "penny": "Penny"}
_SKIP_NAME = re.compile(r"warrant|\bunits?\b|\brights?\b|preferred|depositary shares|notes due|acquisition corp", re.I)


_cache_lock = __import__("threading").Lock()   # the scan thread and search requests share the price cache


def atomic_write(path, content) -> None:
    """Write to a temp file, then swap it in: readers never see a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(content, (bytes, bytearray)):
        tmp.write_bytes(content)
    else:
        tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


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
        atomic_write(cache, json.dumps(rows))
        for old in config.DATA_DIR.glob("universe_*.json"):  # keep only today's list (each is ~2.5 MB)
            if old != cache:
                old.unlink(missing_ok=True)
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
    with _cache_lock:
        return _download_prices_locked(tickers, period, force)


def _download_prices_locked(tickers: list[str], period: str, force: bool) -> dict[str, pd.DataFrame]:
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
        atomic_write(cache, pickle.dumps(have))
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


# ---------------- live quotes (refreshed by the UI every ~10 s) ----------------
import threading as _threading
import time as _time
from datetime import time as _dtime
from zoneinfo import ZoneInfo as _ZoneInfo

_NY = _ZoneInfo("America/New_York")
QUOTE_TTL = 8.0               # seconds a quote is reused, shared by every open browser tab
MAX_LIVE_TICKERS = 80
_quotes: dict[str, dict] = {}
_quote_lock = _threading.Lock()


def market_state(now=None) -> str:
    """US session by New York clock (exchange holidays not included)."""
    now = now or datetime.now(_NY)
    if now.weekday() >= 5:
        return "closed"
    t = now.time()
    if _dtime(9, 30) <= t < _dtime(16, 0):
        return "open"
    if _dtime(4, 0) <= t < _dtime(9, 30):
        return "pre-market"
    if _dtime(16, 0) <= t < _dtime(20, 0):
        return "after-hours"
    return "closed"


_daily_mem: dict = {"day": None, "closes": {}}


def _official_prev_close(ticker: str, before) -> float | None:
    """Previous official close from today's daily-price cache (the 1-minute bars miss the closing auction)."""
    day = date.today()
    if _daily_mem["day"] != day:
        cache = config.DATA_DIR / f"prices_{day:%Y%m%d}.pkl"
        frames = pickle.loads(cache.read_bytes()) if cache.exists() else {}
        _daily_mem.update(day=day, closes={t: f["Close"].iloc[-5:] for t, f in frames.items()})
    c = _daily_mem["closes"].get(ticker)
    if c is None:
        return None
    c = c[[d.date() < before for d in c.index]]
    return float(c.iloc[-1]) if len(c) else None


def _parse_quote(ticker: str, df: pd.DataFrame) -> dict | None:
    c = df["Close"].dropna()
    if c.empty:
        return None
    idx = c.index.tz_convert(_NY) if c.index.tz is not None else c.index.tz_localize("UTC").tz_convert(_NY)
    c.index = idx
    last_ts = idx[-1]
    prev_close = _official_prev_close(ticker, last_ts.date())
    if prev_close is None:  # fall back to the last regular-session minute of the previous day
        prev = c[(idx.date < last_ts.date()) & (idx.time <= _dtime(16, 0))]
        prev_close = float(prev.iloc[-1]) if len(prev) else None
    price = float(c.iloc[-1])
    return {
        "price": round(price, 4), "time": last_ts.strftime("%Y-%m-%d %H:%M"),
        "prev_close": round(prev_close, 4) if prev_close else None,
        "change_pct": round((price / prev_close - 1) * 100, 2) if prev_close else None,
        "session": market_state(last_ts.to_pydatetime()),
    }


def live_quotes(tickers: list[str]) -> dict[str, dict]:
    """Latest 1-minute prices (incl. pre/after-hours) from Yahoo. Free data: may lag a few minutes."""
    tickers = list(dict.fromkeys(tickers))[:MAX_LIVE_TICKERS]
    def stale(t):
        return _time.time() - _quotes.get(t, {}).get("_ts", 0) > QUOTE_TTL
    if any(stale(t) for t in tickers):
        with _quote_lock:                      # one Yahoo request at a time; others reuse its result
            todo = [t for t in tickers if stale(t)]
            if todo:
                raw = yf.download(todo, period="2d", interval="1m", prepost=True, group_by="ticker",
                                  progress=False, threads=True)
                now = _time.time()
                for t in todo:
                    try:
                        df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                        q = _parse_quote(t, df)
                    except Exception:
                        q = None
                    _quotes[t] = {**(q or {"price": None}), "_ts": now}
    return {t: {k: v for k, v in _quotes[t].items() if k != "_ts"} for t in tickers if t in _quotes}


# ---------------- earnings dates (holding through earnings = gap risk the stop can't control) ----------------
def earnings_dates(tickers: list[str]) -> dict[str, str | None]:
    """Next earnings date per ticker from Yahoo (best effort, parallel, cached for the day)."""
    from concurrent.futures import ThreadPoolExecutor

    cache = config.DATA_DIR / f"earnings_{date.today():%Y%m%d}.json"
    have = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [t for t in dict.fromkeys(tickers) if t not in have]

    def one(t):
        try:
            cal = yf.Ticker(t).calendar or {}
            d = cal.get("Earnings Date")
            d = d[0] if isinstance(d, list) and d else d
            return t, d.isoformat() if hasattr(d, "isoformat") else None
        except Exception:
            return t, None

    if todo:
        with ThreadPoolExecutor(8) as ex:
            have.update(dict(ex.map(one, todo)))
        atomic_write(cache, json.dumps(have))
        for old in config.DATA_DIR.glob("earnings_*.json"):
            if old != cache:
                old.unlink(missing_ok=True)
    return {t: have.get(t) for t in tickers}


def days_until(iso: str | None) -> int | None:
    if not iso:
        return None
    return (date.fromisoformat(iso[:10]) - date.today()).days

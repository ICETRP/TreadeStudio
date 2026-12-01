"""Full scan: universe -> prices -> indicators -> segment pulse -> setups -> backtest. Runs in a background thread."""
import json
import threading
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, data, strategies
from .indicators import add_indicators

RESULT_FILE = config.DATA_DIR / "scan.json"
_status = {"state": "idle", "step": "", "progress": 0, "error": None, "started": None, "finished": None}
_lock = threading.Lock()


def status() -> dict:
    return dict(_status)


def latest() -> dict | None:
    return json.loads(RESULT_FILE.read_text(encoding="utf-8")) if RESULT_FILE.exists() else None


def start(force: bool = False) -> bool:
    with _lock:
        if _status["state"] == "running":
            return False
        _status.update(state="running", step="Starting", progress=0, error=None,
                       started=datetime.now(timezone.utc).isoformat(timespec="seconds"), finished=None)
    threading.Thread(target=_run, args=(force,), daemon=True).start()
    return True


def _step(text: str, pct: int):
    _status.update(step=text, progress=pct)


def _f(x, nd=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


# ---------------- segment pulse ----------------
def _label(score: float) -> str:
    return ("Hot" if score >= 65 else "Warming" if score >= 55 else "Neutral" if score >= 45
            else "Cooling" if score >= 35 else "Cold")


def segment_pulse(frames: dict[str, pd.DataFrame], seg_df: pd.DataFrame, bench_ret21: float | None) -> dict:
    rows = []
    for t in seg_df["ticker"]:
        d = frames.get(t)
        if d is None or len(d) < 210:
            continue
        r = d.iloc[-1]
        rows.append({"ticker": t, "above50": r.Close > r.sma50, "above200": r.Close > r.sma200,
                     "ret5": r.ret5, "ret21": r.ret21, "ret63": r.ret63, "rel_vol": r.rel_vol,
                     "near_high": r.Close >= 0.98 * r.hi252, "near_low": r.Close <= 1.02 * r.lo252,
                     "up_today": r.Close > d.iloc[-2].Close})
    if not rows:
        return {}
    m = pd.DataFrame(rows).merge(seg_df[["ticker", "name", "sector", "price", "market_cap"]], on="ticker")
    pct50, pct200 = m["above50"].mean() * 100, m["above200"].mean() * 100
    med21 = m["ret21"].median()
    highs, lows = m["near_high"].mean() * 100, m["near_low"].mean() * 100
    score = (0.35 * pct50 + 0.20 * pct200 + 0.25 * float(np.clip(50 + med21 * 5, 0, 100))
             + 0.20 * float(np.clip(50 + (highs - lows) * 2, 0, 100)))
    sectors = (m.groupby("sector").agg(n=("ticker", "size"), ret21=("ret21", "median"), above50=("above50", "mean"))
               .query("n >= 3").sort_values("ret21", ascending=False))
    sector_list = [{"sector": s, "n": int(v.n), "ret21": _f(v.ret21, 1), "above50": round(v.above50 * 100)}
                   for s, v in sectors.iterrows()]
    movers = m.sort_values("ret5", ascending=False).head(6)

    # equal-weight segment index (last 6 months) for the sparkline
    closes = pd.concat({t: frames[t]["Close"].iloc[-126:] for t in m["ticker"]}, axis=1)
    norm = (closes / closes.iloc[0]).mean(axis=1) * 100
    return {
        "score": round(score), "label": _label(score), "stocks": len(m),
        "pct_above_50": round(pct50), "pct_above_200": round(pct200),
        "median_ret5": _f(m["ret5"].median(), 1), "median_ret21": _f(med21, 1), "median_ret63": _f(m["ret63"].median(), 1),
        "vs_spy_21": _f(med21 - bench_ret21, 1) if bench_ret21 is not None else None,
        "pct_near_high": round(highs), "pct_near_low": round(lows),
        "advancers_pct": round(m["up_today"].mean() * 100), "avg_rel_vol": _f(m["rel_vol"].mean(), 2),
        "hot_sectors": sector_list[:3], "cold_sectors": sector_list[-2:][::-1] if len(sector_list) > 3 else [],
        "movers": [{"ticker": x.ticker, "name": x.name, "ret5": _f(x.ret5, 1), "rel_vol": _f(x.rel_vol, 1)}
                   for x in movers.itertuples()],
        "spark": [round(v, 2) for v in norm.dropna().tolist()],
    }


def market_regime(frames: dict[str, pd.DataFrame]) -> dict:
    spy, vix = frames.get("SPY"), frames.get("^VIX")
    if spy is None:
        return {"label": "Unknown"}
    r = spy.iloc[-1]
    v = float(vix["Close"].iloc[-1]) if vix is not None else None
    up = r.Close > r.sma50 > r.sma200
    down = r.Close < r.sma50 < r.sma200
    label = ("Risk-on" if up and (v is None or v < 20) else "Risk-off" if down or (v and v > 28)
             else "Mixed")
    return {"label": label, "spy": _f(r.Close), "spy_ret21": _f(r.ret21, 1), "spy_above50": bool(r.Close > r.sma50),
            "spy_above200": bool(r.Close > r.sma200), "vix": _f(v, 1)}


# ---------------- setups + backtest ----------------
def _rs_ranks(frames, tickers) -> pd.DataFrame:
    """Per-day percentile rank of 63-day return within the segment (0..1)."""
    ret = pd.concat({t: frames[t]["ret63"] for t in tickers if t in frames}, axis=1)
    return ret.rank(axis=1, pct=True)


def _simulate(d: pd.DataFrame, i: int, sig: dict) -> tuple[float, int, int] | None:
    """Enter if price trades through the entry within 3 days; exit at stop / 3R / 20-day time stop.
    Stop moves to breakeven after 1.5R. Same-bar stop+target counts as a stop (conservative)."""
    o, h, l, c = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
    n, entry, stop = len(d), sig["entry"], sig["stop"]
    start = None
    for j in range(i + 1, min(i + 4, n)):
        if h[j] >= entry:
            start, fill = j, max(entry, o[j])
            break
    if start is None:
        return None
    risk = fill - stop
    if risk <= 0:
        return None
    t1, t2 = fill + strategies.T1_R * risk, fill + strategies.T2_R * risk
    cur = stop
    last = min(start + 20, n - 1)
    for k in range(start, last + 1):
        if l[k] <= cur:
            px = cur if k == start else min(cur, o[k])
            return (px - fill) / risk, k - start + 1, k
        if h[k] >= t2:
            return strategies.T2_R, k - start + 1, k
        if h[k] >= t1:
            cur = max(cur, fill)
    return (c[last] - fill) / risk, last - start + 1, last


def scan_segment(frames, seg: str, seg_df: pd.DataFrame, backtest: dict) -> list[dict]:
    tickers = [t for t in seg_df["ticker"] if t in frames and len(frames[t]) >= 210]
    if not tickers:
        return []
    ranks = _rs_ranks(frames, tickers)
    meta = seg_df.set_index("ticker")
    setups = []
    for t in tickers:
        d = frames[t]
        rs_series = ranks[t].reindex(d.index).fillna(0.5)
        rows = list(d.itertuples())
        for name, check in strategies.CHECKS.items():
            # live signal on the latest bar
            sig = check(rows[-1], float(rs_series.iloc[-1]), seg)
            if sig:
                m = meta.loc[t]
                setups.append({"ticker": t, "name": m["name"], "sector": m["sector"], "segment": seg,
                               "market_cap": float(m["market_cap"]), **sig})
            # backtest over the past ~year, one open trade at a time per ticker
            stats = backtest.setdefault(f"{name}|{seg}", [])
            i, end = 200, len(rows) - 4
            while i < end:
                s = check(rows[i], float(rs_series.iloc[i]), seg)
                if s:
                    res = _simulate(d, i, s)
                    if res:
                        stats.append(res[:2])
                        i = res[2] + 1
                        continue
                i += 1
    return setups


def _bt_summary(trades: list[tuple[float, int]]) -> dict:
    if not trades:
        return {"trades": 0}
    r = np.array([x[0] for x in trades])
    wins, losses = r[r > 0], r[r <= 0]
    return {"trades": len(r), "win_rate": round(len(wins) / len(r) * 100), "avg_r": round(float(r.mean()), 2),
            "avg_win_r": round(float(wins.mean()), 2) if len(wins) else 0,
            "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else 0,
            "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
            "avg_days": round(float(np.mean([x[1] for x in trades])), 1)}


# ---------------- orchestration ----------------
def _run(force: bool):
    try:
        _step("Loading US stock list (Nasdaq)", 5)
        uni = data.load_universe(force=force)
        segs = data.segment_universe(uni)
        tickers = [t for s in segs.values() for t in s["ticker"]] + data.BENCHMARKS
        _step(f"Downloading 2 years of prices for {len(tickers)} stocks (Yahoo)", 15)
        raw = data.download_prices(tickers, force=force)

        _step("Calculating indicators", 55)
        frames = {t: add_indicators(df) for t, df in raw.items()}
        spy = frames.get("SPY")
        bench21 = float(spy["ret21"].iloc[-1]) if spy is not None else None

        pulse, setups, bt_raw = {}, [], {}
        for i, seg in enumerate(data.SEGMENTS):
            _step(f"Scanning {data.SEGMENT_LABELS[seg]} for trend, setups and backtest", 60 + i * 9)
            pulse[seg] = segment_pulse(frames, segs[seg], bench21)
            setups += scan_segment(frames, seg, segs[seg], bt_raw)

        _step("Saving results", 97)
        setups.sort(key=lambda s: s["score"], reverse=True)
        last_bar = spy.index[-1].strftime("%Y-%m-%d") if spy is not None else None
        result = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_as_of": last_bar,
            "regime": market_regime(frames), "pulse": pulse, "setups": setups,
            "backtest": {k: _bt_summary(v) for k, v in bt_raw.items()},
            "strategies": strategies.STRATEGIES, "segments": data.SEGMENT_LABELS,
            "universe_size": len(uni), "scanned": sum(len(s) for s in segs.values()),
        }
        RESULT_FILE.write_text(json.dumps(result), encoding="utf-8")
        _status.update(state="done", step="Done", progress=100,
                       finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    except Exception as e:
        traceback.print_exc()
        _status.update(state="error", error=f"{type(e).__name__}: {e}", step="Failed")


def frame_for(ticker: str) -> pd.DataFrame:
    """Indicators for one ticker (watchlist), using today's cache when possible."""
    raw = data.download_prices([ticker])
    if ticker not in raw:
        raise ValueError(f"No price data for {ticker}")
    return add_indicators(raw[ticker])

"""Full scan: universe -> prices -> indicators -> segment pulse -> setups -> backtest. Runs in a background thread."""
import json
import math
import threading
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, data, strategies
from .indicators import add_indicators

RESULT_FILE = config.DATA_DIR / "scan.json"
TRADES_FILE = config.DATA_DIR / "trades.json"   # every simulated past trade, used to grade searched tickers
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
    """Simulate one signal with its strategy's own exit. Returns (R multiple, days held, exit bar index).
    Entry: through the entry price within 3 days (or at the signal close for close-entry rules).
    Exits: rr = stop / 3R / 20-day time stop, stop to breakeven after 1.5R; trail_low10/20 = break of the prior
    10/20-day low; trail_ma150 = close below the 150-day avg; mean_sma5 = first close above the 5-day avg (max 10).
    When a stop and a target are hit on the same bar, the stop counts (conservative)."""
    o, h, l, c = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
    n, entry, stop, kind = len(d), sig["entry"], sig["stop"], sig.get("exit", "rr")
    if sig.get("entry_at_close"):
        start, fill = i + 1, c[i]
        if start >= n:
            return None
    else:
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

    def stopped(k, level):
        return l[k] <= level, (level if k == start and not sig.get("entry_at_close") else min(level, o[k]))

    if kind == "rr":
        t1, t2 = fill + strategies.T1_R * risk, fill + strategies.T2_R * risk
        cur, last = stop, min(start + 20, n - 1)
        for k in range(start, last + 1):
            hit, px = stopped(k, cur)
            if hit:
                return (px - fill) / risk, k - start + 1, k
            if h[k] >= t2:
                return strategies.T2_R, k - start + 1, k
            if h[k] >= t1:
                cur = max(cur, fill)
        return (c[last] - fill) / risk, last - start + 1, last

    if kind == "mean_sma5":
        s5, last = d["sma5"].values, min(start + 9, n - 1)
        for k in range(start, last + 1):
            hit, px = stopped(k, stop)
            if hit:
                return (px - fill) / risk, k - start + 1, k
            if c[k] > s5[k]:
                return (c[k] - fill) / risk, k - start + 1, k
        return (c[last] - fill) / risk, last - start + 1, last

    # trailing exits: initial stop, then the trailing level, no fixed target (max ~6 months)
    last = min(start + 120, n - 1)
    trail = {"trail_low10": d["lo10_prev"].values, "trail_low20": d["lo20_prev"].values}.get(kind)
    ma150 = d["sma150"].values
    cur = stop
    for k in range(start, last + 1):
        if trail is not None and k > start and not math.isnan(trail[k]):
            cur = max(cur, trail[k])
        hit, px = stopped(k, cur)
        if hit:
            return (px - fill) / risk, k - start + 1, k
        if kind == "trail_ma150" and k > start and c[k] < ma150[k]:
            return (c[k] - fill) / risk, k - start + 1, k
    return (c[last] - fill) / risk, last - start + 1, last


def sector_ranks(frames, seg_df: pd.DataFrame, tickers: list[str]) -> dict[str, float]:
    """Each sector's percentile (0..1) by median 1-month return within the segment today (sectors with 3+ stocks)."""
    sec = seg_df.set_index("ticker")["sector"]
    r = pd.Series({t: frames[t]["ret21"].iloc[-1] for t in tickers})
    g = r.groupby(sec.reindex(r.index)).agg(["median", "size"])
    g = g[g["size"] >= 3]
    return g["median"].rank(pct=True).to_dict() if len(g) else {}


def boosters(r, sector_pct: float | None) -> dict:
    """Extra conditions that improved results in BOTH halves of the past year (see README: research)."""
    return {"hot_sector": sector_pct is not None and sector_pct >= 0.7,
            "weak_sector": sector_pct is not None and sector_pct <= 0.3,
            "sector_pct": None if sector_pct is None else round(sector_pct * 100),
            "volume_surge": bool(r.rel_vol > 1.5),
            "near_high": bool(r.hi252 and r.Close >= 0.95 * r.hi252)}


def booster_count(b: dict) -> int:
    return int(b.get("hot_sector", False)) + int(b.get("volume_surge", False)) + int(b.get("near_high", False)) \
        - int(b.get("weak_sector", False))


def edge_health(tdf: pd.DataFrame, today: pd.Timestamp) -> dict:
    """How the strategies' signals did recently: trades entered 30-90 days ago (all finished, no look-ahead)."""
    d = pd.to_datetime(tdf["date"])
    m = tdf[(d >= today - pd.Timedelta(days=90)) & (d < today - pd.Timedelta(days=30))]
    if len(m) < 30:
        return {"status": "Unknown", "trades": int(len(m))}
    s = _bt_summary(m["r"].to_numpy())
    status = "Working" if s["avg_r"] >= 0.1 else "Mixed" if s["avg_r"] >= -0.05 else "Cold"
    by_strat = {k: _bt_summary(g["r"].to_numpy()) for k, g in m.groupby("strategy")}
    return {**s, "status": status, "risk_factor": 1.0 if status == "Working" else 0.75 if status == "Mixed" else 0.5,
            "window": "signals entered 30-90 days ago", "by_strategy": by_strat}


def vol_band(rel_vol: float) -> str:
    return "low" if rel_vol < 1.0 else "normal" if rel_vol < 1.5 else "high"


def risk_band(risk_pct: float) -> str:
    return "tight" if risk_pct <= 3 else "normal" if risk_pct <= 6 else "wide"


def scan_segment(frames, seg: str, seg_df: pd.DataFrame, trades: list, mkt_up: pd.Series) -> list[dict]:
    """Live setups on the latest bar + every past signal simulated, tagged with the conditions it fired in."""
    tickers = [t for t in seg_df["ticker"] if t in frames and len(frames[t]) >= 210]
    if not tickers:
        return []
    ranks = _rs_ranks(frames, tickers)
    meta = seg_df.set_index("ticker")
    today_up = bool(mkt_up.iloc[-1]) if len(mkt_up) else True
    sector_rank = sector_ranks(frames, seg_df, tickers)
    setups = []
    for t in tickers:
        d = frames[t]
        rs_series = ranks[t].reindex(d.index).fillna(0.5)
        up = mkt_up.reindex(d.index).ffill().fillna(True).astype(bool).values
        rows = list(d.itertuples())
        for name, check in strategies.CHECKS.items():
            sig = check(rows[-1], float(rs_series.iloc[-1]), seg)
            if sig:
                m = meta.loc[t]
                setups.append({"ticker": t, "name": m["name"], "sector": m["sector"], "segment": seg,
                               "market_cap": float(m["market_cap"]), **sig,
                               "boosters": boosters(rows[-1], sector_rank.get(m["sector"])),
                               "cond": {"strategy": name, "segment": seg, "market_up": today_up,
                                        "volume": vol_band(sig["rel_vol"]), "stop": risk_band(sig["risk_pct"])}})
            # backtest over the past ~year, one open trade at a time per ticker
            i, end = 221, len(rows) - 4  # 221: the 200-day avg needs a month of history to have a slope
            while i < end:
                s = check(rows[i], float(rs_series.iloc[i]), seg)
                if s:
                    res = _simulate(d, i, s)
                    if res:
                        trades.append({"date": d.index[i].strftime("%Y-%m-%d"), "strategy": name, "segment": seg,
                                       "market_up": bool(up[i]),
                                       "volume": vol_band(s["rel_vol"]), "stop": risk_band(s["risk_pct"]),
                                       "r": float(res[0]), "days": int(res[1])})
                        i = res[2] + 1
                        continue
                i += 1
    return setups


def _bt_summary(r: np.ndarray, days: np.ndarray | None = None) -> dict:
    if len(r) == 0:
        return {"trades": 0}
    wins, losses = r[r > 0], r[r <= 0]
    out = {"trades": int(len(r)), "win_rate": round(len(wins) / len(r) * 100), "avg_r": round(float(r.mean()), 2),
           "avg_win_r": round(float(wins.mean()), 2) if len(wins) else 0,
           "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else 0,
           "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
           "hit_t2": round(float((r >= strategies.T2_R - 0.01).mean() * 100))}
    if days is not None:
        out["avg_days"] = round(float(days.mean()), 1)
    return out


# Most specific match first; fall back to broader groups until there are enough past trades to be meaningful.
ODDS_LEVELS = [
    (("strategy", "segment", "market_up", "volume", "stop"), "same strategy, segment, market, volume and stop size"),
    (("strategy", "segment", "market_up", "volume"), "same strategy, segment, market and volume"),
    (("strategy", "segment", "market_up"), "same strategy, segment and market condition"),
    (("strategy", "segment"), "same strategy and segment"),
]
MIN_SIMILAR = 30


def grade(odds: dict) -> str:
    """A = clearly positive history, B = positive, C = break-even, D = lost money, ? = too few trades."""
    if odds.get("trades", 0) < 20:
        return "?"
    r = odds["avg_r"]
    return "A" if r >= 0.15 else "B" if r >= 0.07 else "C" if r >= 0 else "D"


def attach_odds(setups: list[dict], tdf: pd.DataFrame) -> None:
    for s in setups:
        c = s.pop("cond")
        odds = {"trades": 0}
        for keys, label in ODDS_LEVELS:
            m = tdf
            for k in keys:
                m = m[m[k] == c[k]]
            if len(m) >= MIN_SIMILAR or keys == ODDS_LEVELS[-1][0]:
                odds = {**_bt_summary(m["r"].to_numpy()), "matched_on": label}
                break
        s["conditions"] = {"market_up": c["market_up"], "volume": c["volume"], "stop": c["stop"]}
        s["odds"] = odds
        s["grade"] = grade(odds)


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
        frames = {t: add_indicators(df) for t, df in raw.items() if t in set(tickers)}
        del raw  # the indicator frames hold everything needed from here on
        spy = frames.get("SPY")
        bench21 = float(spy["ret21"].iloc[-1]) if spy is not None else None

        mkt_up = (spy["Close"] > spy["sma50"]) if spy is not None else pd.Series(dtype=bool)
        pulse, setups, trades = {}, [], []
        for i, seg in enumerate(data.SEGMENTS):
            _step(f"Scanning {data.SEGMENT_LABELS[seg]} for trend, setups and backtest", 60 + i * 9)
            pulse[seg] = segment_pulse(frames, segs[seg], bench21)
            setups += scan_segment(frames, seg, segs[seg], trades, mkt_up)

        _step("Calculating historical odds", 96)
        tdf = pd.DataFrame(trades)
        data.atomic_write(TRADES_FILE, tdf.to_json(orient="records"))
        attach_odds(setups, tdf)
        _step("Checking earnings dates", 97)
        worth = [s["ticker"] for s in setups if s["grade"] in ("A", "B", "C")][:80]
        try:
            earn = data.earnings_dates(worth)
        except Exception:
            earn = {}
        for s in setups:
            iso = earn.get(s["ticker"])
            s["earnings"] = {"date": iso, "days": data.days_until(iso)}
        order = {"A": 0, "B": 1, "C": 2, "?": 3, "D": 4}
        setups.sort(key=lambda s: (order[s["grade"]], -booster_count(s["boosters"]), -s["odds"].get("avg_r", -9), -s["score"]))
        backtest = {f"{k[0]}|{k[1]}": _bt_summary(g["r"].to_numpy(), g["days"].to_numpy())
                    for k, g in tdf.groupby(["strategy", "segment"])}
        by_market = {("up" if k else "down"): _bt_summary(g["r"].to_numpy())
                     for k, g in tdf.groupby("market_up")}
        by_volume = {k: _bt_summary(g["r"].to_numpy()) for k, g in tdf.groupby("volume")}
        by_stop = {k: _bt_summary(g["r"].to_numpy()) for k, g in tdf.groupby("stop")}
        _step("Saving results", 98)
        last_bar = spy.index[-1].strftime("%Y-%m-%d") if spy is not None else None
        result = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_as_of": last_bar,
            "regime": market_regime(frames), "pulse": pulse, "setups": setups,
            "backtest": backtest,
            "edge_factors": {"market": by_market, "volume": by_volume, "stop": by_stop, "all": _bt_summary(tdf["r"].to_numpy())},
            "edge_health": edge_health(tdf, spy.index[-1] if spy is not None else pd.Timestamp.today()),
            "strategies": strategies.STRATEGIES, "segments": data.SEGMENT_LABELS,
            "universe_size": len(uni), "scanned": sum(len(s) for s in segs.values()),
        }
        data.atomic_write(RESULT_FILE, json.dumps(result))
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


def load_trades() -> pd.DataFrame | None:
    return pd.read_json(TRADES_FILE, orient="records") if TRADES_FILE.exists() else None


# ---------------- automatic scans (results never go stale) ----------------
import time as _time
from datetime import date as _date, time as _dtime, timedelta as _td

AUTO_SCAN_AFTER = _dtime(16, 20)   # New York time: 20 min after the close, once Yahoo has the final daily bar
_auto_done: set = set()            # (kind, day) attempts, so a holiday or an error can't trigger endless rescans


def expected_session(now=None) -> _date:
    """Date of the most recent US session whose close should already be in the data (holidays not handled)."""
    now = now or datetime.now(data._NY)
    d = now.date()
    if now.weekday() >= 5 or now.time() < _dtime(16, 0):
        d -= _td(days=1)
    while d.weekday() >= 5:
        d -= _td(days=1)
    return d


def freshness() -> dict:
    scan = latest()
    exp = expected_session()
    as_of = scan.get("data_as_of") if scan else None
    outdated_rules = bool(scan) and set(scan.get("strategies", {})) != set(strategies.STRATEGIES)
    return {"data_as_of": as_of, "expected_session": exp.isoformat(), "outdated_rules": outdated_rules,
            "stale": as_of is None or as_of < exp.isoformat() or outdated_rules,
            "auto_scan": f"weekdays after {AUTO_SCAN_AFTER:%H:%M} New York time, and on startup if results are old"}


def auto_scan_loop():
    """Background loop: catch up when results are old, and rescan after every close with fresh downloads."""
    _time.sleep(20)  # let the server finish starting
    while True:
        try:
            now = datetime.now(data._NY)
            f = freshness()
            if f["stale"] and _status["state"] != "running":
                after_close = now.weekday() < 5 and now.time() >= AUTO_SCAN_AFTER
                kind = ("close", now.date()) if after_close else ("catchup", now.date())
                if kind not in _auto_done:
                    _auto_done.add(kind)
                    # after the close, force fresh downloads: today's cache may hold pre-close prices
                    start(force=after_close)
        except Exception:
            traceback.print_exc()
        _time.sleep(600)  # check every 10 minutes

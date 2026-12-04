"""On-demand analysis of any ticker(s): same rules, grades and levels as the scan, for stocks outside it too."""
import math

import pandas as pd

from . import config, data, scanner, strategies
from .indicators import add_indicators

MAX_TICKERS = 20


def _f(x, nd=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def classify(row: dict | None, price: float) -> str:
    """Same cap rules as the scan. Stocks missing from Nasdaq's list are classed by price only."""
    c = config
    mcap = row["market_cap"] if row else None
    if price < c.PENNY_PRICE_MAX and (mcap is None or mcap < c.MID_CAP_MIN):
        return "penny"
    if mcap is None:
        return "small"
    if mcap >= c.LARGE_CAP_MIN:
        return "large"
    if mcap >= c.MID_CAP_MIN:
        return "mid"
    return "small"


def _rs_rank(ticker_ret63: float, segment: str, frames: dict, segs: dict) -> float:
    """Percentile of the stock's 3-month return among the scanned stocks of its segment (0..1)."""
    peers = []
    for t in segs.get(segment, pd.DataFrame(columns=["ticker"]))["ticker"]:
        f = frames.get(t)
        if f is not None and len(f) > 64:
            peers.append(f["Close"].iloc[-1] / f["Close"].iloc[-64] - 1)
    if not peers or ticker_ret63 is None or math.isnan(ticker_ret63):
        return 0.5
    return sum(p <= ticker_ret63 / 100 for p in peers) / len(peers)


def _sector_pct(sector: str | None, segment: str, frames: dict, segs: dict) -> float | None:
    if not sector or segment not in segs:
        return None
    sdf = segs[segment]
    tk = [t for t in sdf["ticker"] if t in frames and len(frames[t]) > 30]
    if not tk:
        return None
    ret21 = {t: frames[t]["Close"].iloc[-1] / frames[t]["Close"].iloc[-22] - 1 for t in tk}
    g = pd.Series(ret21).groupby(sdf.set_index("ticker")["sector"].reindex(tk)).agg(["median", "size"])
    g = g[g["size"] >= 3]
    return float(g["median"].rank(pct=True).get(sector)) if sector in g.index else None


def _playbook(r, rs: float, seg: str, market_up: bool, trades) -> list[dict]:
    """All strategies for one stock, each with conditions, levels and how that strategy did historically."""
    pb = strategies.playbook(r, rs, seg)
    for item in pb:
        plan = item["plan"]
        if plan and trades is not None and len(trades):
            tmp = [{"cond": {"strategy": item["strategy"], "segment": seg, "market_up": market_up,
                             "volume": scanner.vol_band(plan["rel_vol"]), "stop": scanner.risk_band(plan["risk_pct"])}}]
            scanner.attach_odds(tmp, trades)
            item["odds"], item["grade"] = tmp[0]["odds"], tmp[0]["grade"]
    return pb


def analyze(tickers: list[str]) -> dict:
    tickers = list(dict.fromkeys(tickers))[:MAX_TICKERS]
    uni = data.load_universe()
    meta = uni.set_index("ticker").to_dict("index")
    segs = data.segment_universe(uni)
    frames = data.download_prices(tickers + ["SPY"])
    spy = add_indicators(frames["SPY"]) if "SPY" in frames else None
    market_up = bool(spy["Close"].iloc[-1] > spy["sma50"].iloc[-1]) if spy is not None else True
    trades = scanner.load_trades()
    scan = scanner.latest() or {}
    labels = {k: v["label"] for k, v in strategies.STRATEGIES.items()}
    try:
        earn = data.earnings_dates(tickers)
    except Exception:
        earn = {}

    results, not_found = [], []
    for t in tickers:
        raw = frames.get(t)
        if raw is None or len(raw) < 60:
            not_found.append(t)
            continue
        d = add_indicators(raw)
        r = d.iloc[-1]
        m = meta.get(t)
        seg = classify(m, float(r.Close))
        rs = _rs_rank(r.ret63, seg, frames, segs)
        rows = list(d.itertuples())
        sec_pct = _sector_pct(m["sector"] if m else None, seg, frames, segs)
        boost = scanner.boosters(rows[-1], sec_pct)

        setups = []
        if len(d) >= 221:
            for name, check in strategies.CHECKS.items():
                sig = check(rows[-1], rs, seg)
                if sig:
                    setups.append({**sig, "ticker": t, "segment": seg, "strategy_label": labels[name], "boosters": boost,
                                   "cond": {"strategy": name, "segment": seg, "market_up": market_up,
                                            "volume": scanner.vol_band(sig["rel_vol"]),
                                            "stop": scanner.risk_band(sig["risk_pct"])}})
            if trades is not None and len(trades):
                scanner.attach_odds(setups, trades)
            else:
                for s in setups:
                    s.pop("cond")
                    s.update(odds={"trades": 0}, grade="?")
            order = {"A": 0, "B": 1, "C": 2, "?": 3, "D": 4}
            setups.sort(key=lambda s: (order[s["grade"]], -s["odds"].get("avg_r", -9)))

        hi252, lo252 = r.hi252, r.lo252
        pos52 = (r.Close - lo252) / (hi252 - lo252) * 100 if _f(hi252) and _f(lo252) and hi252 > lo252 else None
        trend = ("Strong uptrend" if r.Close > r.sma20 > r.sma50 > r.sma200 else
                 "Uptrend" if r.Close > r.sma50 > r.sma200 else
                 "Downtrend" if r.Close < r.sma50 < r.sma200 else "Mixed / sideways") if _f(r.sma200) else "Not enough history"
        results.append({
            "ticker": t, "name": m["name"] if m else t, "sector": m["sector"] if m else "",
            "market_cap": m["market_cap"] if m else None, "segment": seg, "in_scan": any(t == s["ticker"] for s in scan.get("setups", [])),
            "price": _f(r.Close, 4), "as_of": d.index[-1].strftime("%Y-%m-%d"),
            "trend": trend, "rs_rank": round(rs * 100),
            "above": {"sma20": bool(r.Close > r.sma20), "sma50": bool(r.Close > r.sma50),
                      "sma200": bool(r.Close > r.sma200) if _f(r.sma200) else None},
            "ret": {"1w": _f(r.ret5, 1), "1m": _f(r.ret21, 1), "3m": _f(r.ret63, 1), "6m": _f(r.ret126, 1)},
            "rsi": _f(r.rsi, 1), "atr": _f(r.atr, 4), "atr_pct": _f(r.atr / r.Close * 100, 1), "rel_vol": _f(r.rel_vol, 2),
            "hi52": _f(hi252, 4), "lo52": _f(lo252, 4), "pos52": _f(pos52, 0),
            "levels": {  # what to watch when there is no setup today
                "breakout_above": _f(r.hi50_prev, 4), "pullback_zone": _f(r.ema21, 4),
                "sma50": _f(r.sma50, 4), "sma200": _f(r.sma200, 4), "recent_low_10d": _f(r.lo10, 4),
            },
            "setups": setups, "boosters": boost,
            "playbook": _playbook(rows[-1], rs, seg, market_up, trades) if len(d) >= 221 else [],
            "earnings": {"date": earn.get(t), "days": data.days_until(earn.get(t))},
        })
    return {"market_up": market_up, "results": results, "not_found": not_found,
            "graded": trades is not None, "data_as_of": scan.get("data_as_of")}


def universe_list() -> list[list[str]]:
    uni = data.load_universe()
    return uni.sort_values("dollar_volume", ascending=False)[["ticker", "name"]].values.tolist()

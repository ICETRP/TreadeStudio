"""Rule-based setups. Every entry, stop and target here is computed from price data; the AI never sets them.

Each check takes one bar of indicators (a pandas row / namedtuple) plus the stock's relative-strength rank
(0..1 within its segment) and returns a trade plan or None.
"""
import math

STRATEGIES = {
    "breakout": {
        "label": "Breakout",
        "rule": "Uptrend (price > 50d > 200d avg) pressing on its 50-day high with at least normal volume. Entry just "
                "above the 50-day high; stop below the 10-day low or 2 ATR, whichever is tighter.",
    },
    "pullback": {
        "label": "Pullback to trend",
        "rule": "Strong uptrend (20d > 50d > 200d avg) that dipped to its 21-day EMA and is holding it, RSI 38-60. "
                "Entry above today's high; stop under the 5-day low / 50-day avg.",
    },
    "momentum": {
        "label": "Momentum leader",
        "rule": "Top 15% relative strength in its segment over 3 months, all averages stacked, within 7% of the "
                "52-week high and not overbought. Entry above today's high; stop 2 ATR or under the 20-day avg.",
    },
}
T1_R, T2_R = 1.5, 3.0          # targets as multiples of risk
MAX_RISK_PCT = {"penny": 18.0}  # wider stops tolerated for pennies; everyone else 12%
DEFAULT_MAX_RISK_PCT = 12.0


def _ok(*vals) -> bool:
    return all(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vals)


def _plan(strategy: str, r, entry: float, stop: float, status: str, rs: float, segment: str) -> dict | None:
    if stop >= entry:
        stop = entry - 2 * r.atr
    risk = entry - stop
    if risk <= 0:
        return None
    risk_pct = risk / entry * 100
    if risk_pct > MAX_RISK_PCT.get(segment, DEFAULT_MAX_RISK_PCT):
        return None
    trend = ((r.Close > r.sma20) + (r.sma20 > r.sma50) + (r.sma50 > r.sma200)) / 3
    dist = max(0.0, entry - r.Close)
    score = (30 * rs + 20 * trend + 15 * min((r.rel_vol or 0) / 2, 1)
             + 15 * (1 - min(dist / (2 * r.atr), 1)) + 20 * (1 - min(risk_pct / 12, 1)))
    return {
        "strategy": strategy, "status": status, "score": round(score),
        "price": round(r.Close, 4), "entry": round(entry, 4), "stop": round(stop, 4),
        "t1": round(entry + T1_R * risk, 4), "t2": round(entry + T2_R * risk, 4),
        "risk_pct": round(risk_pct, 2), "atr": round(r.atr, 4), "rsi": round(r.rsi, 1),
        "rel_vol": round(r.rel_vol, 2), "rs_rank": round(rs * 100), "ret21": round(r.ret21, 1),
        "ret63": round(r.ret63, 1),
    }


def check_breakout(r, rs: float, segment: str) -> dict | None:
    if not _ok(r.sma50, r.sma200, r.hi50_prev, r.atr, r.lo10, r.bb_width_rank, r.rel_vol, r.ret63):
        return None
    if not (r.Close > r.sma50 > r.sma200):
        return None
    trig = r.hi50_prev
    if r.Close < 0.97 * trig:
        return None
    if r.Close > trig:                       # broke out today
        if r.Close > trig * 1.04 or r.rel_vol < 1.3:
            return None                      # too extended, or a breakout nobody bought
        entry, status = r.Close, "Triggered today"
    else:                                    # coiling just under the high
        if r.rel_vol < 1.0:  # research: quiet coils without volume did worse in both halves of the year
            return None
        entry, status = trig * 1.002, "Buy above"
    stop = max(r.lo10, entry - 2 * r.atr)
    return _plan("breakout", r, entry, stop, status, rs, segment)


def check_pullback(r, rs: float, segment: str) -> dict | None:
    if not _ok(r.sma20, r.sma50, r.sma200, r.ema21, r.atr, r.lo5, r.rsi, r.ret63):
        return None
    if not (r.sma20 > r.sma50 > r.sma200 and r.Close > r.sma50 and r.ret63 > 0):
        return None
    if not (38 <= r.rsi <= 60 and r.lo5 <= r.ema21 * 1.01 and r.Close >= r.ema21 * 0.98):
        return None
    entry = r.High * 1.002
    stop = min(r.lo5, r.sma50) - 0.25 * r.atr
    return _plan("pullback", r, entry, stop, "Buy above", rs, segment)


def check_momentum(r, rs: float, segment: str) -> dict | None:
    if not _ok(r.sma20, r.sma50, r.sma200, r.hi252, r.atr, r.rsi, r.ret21):
        return None
    if rs < 0.85 or not (r.Close > r.sma20 > r.sma50 > r.sma200):
        return None
    if r.Close < 0.93 * r.hi252 or r.rsi >= 78 or r.ret21 <= 0:
        return None
    entry = r.High * 1.002
    stop = min(entry - 0.5 * r.atr, max(entry - 2 * r.atr, r.sma20 - 0.5 * r.atr))
    return _plan("momentum", r, entry, stop, "Buy above", rs, segment)


CHECKS = {"breakout": check_breakout, "pullback": check_pullback, "momentum": check_momentum}


def exit_advice(d, entry: float, stop: float | None) -> dict:
    """Exit/hold signals for a position or watched stock, from its latest bar."""
    r = d.iloc[-1]
    prev = d.iloc[-2]
    signals, action = [], "HOLD"
    stop = stop if stop else entry - 2 * r.atr
    risk = entry - stop
    r_mult = (r.Close - entry) / risk if risk > 0 else 0.0

    def flag(level, text):
        nonlocal action
        signals.append({"level": level, "text": text})
        order = {"HOLD": 0, "TIGHTEN": 1, "TAKE PROFIT": 2, "EXIT": 3}
        if order[level] > order[action]:
            action = level

    if r.Close <= stop:
        flag("EXIT", f"Closed at/below stop {stop:.2f}")
    if r.Close < r.sma50:
        flag("EXIT", "Closed below the 50-day average: trend broken")
    elif r.Close < r.sma20:
        flag("TIGHTEN", "Closed below the 20-day average: momentum fading")
    if r_mult >= T2_R:
        flag("TAKE PROFIT", f"Reached {T2_R:g}R target: take profits or trail tightly")
    elif r_mult >= T1_R:
        flag("TIGHTEN", f"Reached {T1_R:g}R: consider partial profit, move stop to breakeven")
    if r.rsi >= 75:
        flag("TIGHTEN", f"RSI {r.rsi:.0f}: overextended, pullback risk")
    if r.macd_hist < 0 <= prev.macd_hist:
        flag("TIGHTEN", "MACD momentum turned down today")
    if r.Close < prev.Close and r.rel_vol >= 1.8:
        flag("TIGHTEN", f"Down day on {r.rel_vol:.1f}x volume: distribution")

    trail = max(stop, r.sma20 - 0.25 * r.atr, r.Close - 2.5 * r.atr) if r_mult >= T1_R else stop
    if r_mult >= T1_R:
        trail = max(trail, entry)  # never let a winner turn into a loser
    return {
        "price": round(r.Close, 4), "pnl_pct": round((r.Close / entry - 1) * 100, 2), "r_multiple": round(r_mult, 2),
        "stop": round(stop, 4), "suggested_stop": round(min(trail, r.Close * 0.999), 4),
        "sma20": round(r.sma20, 4), "sma50": round(r.sma50, 4), "rsi": round(r.rsi, 1),
        "action": action, "signals": signals or [{"level": "HOLD", "text": "Trend intact, no exit signal"}],
    }

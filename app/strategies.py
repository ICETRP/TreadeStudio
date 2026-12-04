"""Rule-based setups. Every entry, stop and target here is computed from price data; the AI never sets them.

Each strategy is an evaluator: evaluate(r, rs, segment, full) -> {"conds": [(label, ok)], "qualifies", "plan"}.
- r: one bar of indicators (pandas namedtuple), rs: relative-strength rank 0..1 within the segment.
- full=False (scan/backtest): stops at the first failing condition and only builds a plan when all pass.
- full=True (single-stock view): checks every condition and always returns the levels the rule would use.
Book strategies are the authors' published ideas, re-expressed as daily-bar rules (paraphrased, not quoted);
fundamentals (earnings growth etc.) are not checked.
"""
import math

T1_R, T2_R = 1.5, 3.0          # default targets as multiples of risk
MAX_RISK_PCT = {"penny": 18.0}  # wider stops tolerated for pennies; everyone else 12%
DEFAULT_MAX_RISK_PCT = 12.0

STRATEGIES = {
    "breakout": {"label": "Breakout", "book": "Trading Agent core rules (not from a specific book)", "author": "",
                 "rule": "Uptrend (price > 50d > 200d avg) pressing on its 50-day high with at least normal volume. Entry just "
                         "above the 50-day high; stop below the 10-day low or 2 ATR, whichever is tighter.",
                 "exit": "rr"},
    "pullback": {"label": "Pullback to trend", "book": "Trading Agent core rules (not from a specific book)", "author": "",
                 "rule": "Strong uptrend (20d > 50d > 200d avg) that dipped to its 21-day EMA and is holding it, RSI 38-60. "
                         "Entry above today's high; stop under the 5-day low / 50-day avg.",
                 "exit": "rr"},
    "momentum": {"label": "Momentum leader", "book": "Trading Agent core rules (not from a specific book)", "author": "",
                 "rule": "Top 15% relative strength in its segment over 3 months, all averages stacked, within 7% of the "
                         "52-week high and not overbought. Entry above today's high; stop 2 ATR or under the 20-day avg.",
                 "exit": "rr"},
    "minervini": {"label": "Trend Template + VCP", "book": "Trade Like a Stock Market Wizard", "author": "Mark Minervini",
                  "rule": "Stage-2 trend template (price above a rising 200-day and the 150-day, 50 > 150 > 200, at least 30% "
                          "above the 52-week low and within 25% of the high, strong relative strength) plus volatility "
                          "contracting into a pivot. Entry just above the 15-day pivot high; stop at the 10-day low, never "
                          "more than 8% below entry.",
                  "exit": "rr"},
    "oneil": {"label": "Base breakout (CAN SLIM)", "book": "How to Make Money in Stocks", "author": "William J. O'Neil",
              "rule": "A 7-week base no deeper than 25% that formed near the 52-week high in an uptrend; buy the breakout above "
                      "the base high on volume at least 40% above average. Stop 7-8% below entry (or the 10-day low if "
                      "tighter). Earnings-growth criteria are not checked here.",
              "exit": "rr"},
    "darvas": {"label": "Darvas box", "book": "How I Made $2,000,000 in the Stock Market", "author": "Nicolas Darvas",
               "rule": "A stock near its 52-week high builds a tight box: a top not exceeded for at least 3 days and a floor. "
                       "Buy as it clears the box top; stop just under the box floor; trail the stop up under each new box "
                       "(exit on a break of the 10-day low).",
               "exit": "trail_low10"},
    "weinstein": {"label": "Stage 2 breakout", "book": "Secrets for Profiting in Bull and Bear Markets",
                  "author": "Stan Weinstein",
                  "rule": "Price breaks out of a base above a 30-week (150-day) average that has turned up, after recently being "
                          "below it, on rising volume. Entry above the base high; stop under the base / 30-week average; "
                          "hold while price stays above the 30-week average.",
                  "exit": "trail_ma150"},
    "turtle": {"label": "55-day breakout (Turtle)", "book": "Way of the Turtle", "author": "Curtis Faith",
               "rule": "Buy a new 55-day high. Risk is set in volatility units: stop 2 ATR below entry. Exit when price breaks "
                       "its 20-day low. Few wins, but the winners are meant to be large.",
               "exit": "trail_low20"},
    "holygrail": {"label": "Holy Grail pullback", "book": "Street Smarts", "author": "Linda Bradford Raschke & Laurence Connors",
                  "rule": "In a strong uptrend (ADX above 30, +DI above -DI), price pulls back to the 20-day EMA. Buy above "
                          "the pullback bar's high; stop under the pullback low; first target the recent swing high.",
                  "exit": "rr"},
    "rsi2": {"label": "RSI(2) pullback", "book": "Short Term Trading Strategies That Work",
             "author": "Larry Connors & Cesar Alvarez",
             "rule": "Above the 200-day average, a sharp short-term dip pushes the 2-period RSI below 10. Buy at the close; "
                     "sell on the first close above the 5-day average. A wide 2.5 ATR disaster stop limits the downside.",
             "exit": "mean_sma5"},
}
EXIT_TEXT = {
    "rr": f"Take part at {T1_R:g}R (then stop to breakeven), rest at {T2_R:g}R, or after 20 days",
    "trail_low10": "Trail: exit on a break of the 10-day low",
    "trail_low20": "Trail: exit on a break of the 20-day low",
    "trail_ma150": "Trail: exit on a close below the 30-week (150-day) average",
    "mean_sma5": "Exit on the first close above the 5-day average (max 10 days)",
}


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _plan(strategy: str, r, entry: float, stop: float, status: str, rs: float, segment: str,
          t1: float | None = None, entry_at_close: bool = False) -> dict | None:
    if _nan(entry) or _nan(stop) or _nan(r.atr):
        return None
    if stop >= entry:
        stop = entry - 2 * r.atr
    risk = entry - stop
    if risk <= 0:
        return None
    risk_pct = risk / entry * 100
    max_risk = MAX_RISK_PCT.get(segment, DEFAULT_MAX_RISK_PCT)
    too_wide = risk_pct > max_risk   # rule says skip; the levels are still shown so you can see why
    exit_kind = STRATEGIES[strategy]["exit"]
    if exit_kind == "rr":
        t2v = entry + T2_R * risk
        # a rule-specific first target (e.g. the swing high) is used only when it sits between entry and T2
        t1v = t1 if t1 and not _nan(t1) and entry < t1 < t2v else entry + T1_R * risk
    elif exit_kind == "mean_sma5":
        t1v, t2v = (t1 if t1 and t1 > entry else entry + risk), None
    else:  # trailing exits: no fixed target; show 2R as a first milestone
        t1v, t2v = entry + 2 * risk, None
    trend = ((r.Close > r.sma20) + (r.sma20 > r.sma50) + (r.sma50 > r.sma200)) / 3
    dist = max(0.0, entry - r.Close)
    score = (30 * rs + 20 * trend + 15 * min((r.rel_vol or 0) / 2, 1)
             + 15 * (1 - min(dist / (2 * r.atr), 1)) + 20 * (1 - min(risk_pct / 12, 1)))
    return {
        "strategy": strategy, "status": status, "score": round(score),
        "price": round(r.Close, 4), "entry": round(entry, 4), "stop": round(stop, 4),
        "t1": round(t1v, 4), "t2": round(t2v, 4) if t2v else None,
        "exit": exit_kind, "exit_rule": EXIT_TEXT[exit_kind], "entry_at_close": entry_at_close,
        "risk_pct": round(risk_pct, 2), "too_wide": too_wide, "max_risk_pct": max_risk,
        "atr": round(r.atr, 4), "rsi": round(r.rsi, 1),
        "rel_vol": round(r.rel_vol, 2), "rs_rank": round(rs * 100), "ret21": round(r.ret21, 1),
        "ret63": round(r.ret63, 1),
    }


class _Checks:
    """Collects (label, passed) pairs; in fast mode the evaluator bails out at the first failure."""

    def __init__(self, full: bool):
        self.full, self.items, self.ok = full, [], True

    def need(self, label: str, cond) -> bool:
        passed = bool(cond) if not (isinstance(cond, float) and math.isnan(cond)) else False
        self.items.append((label, passed))
        self.ok &= passed
        return passed or self.full   # keep going only when explaining everything

    def result(self, plan_fn=None) -> dict:
        plan = plan_fn() if plan_fn and (self.ok or self.full) else None
        return {"conds": self.items, "qualifies": self.ok and plan is not None and not plan["too_wide"], "plan": plan}


def _p(x):
    return f"{x:,.2f}" if not _nan(x) else "–"


# ---------------- agent core rules ----------------
def ev_breakout(r, rs, seg, full=False):
    c, trig = _Checks(full), r.hi50_prev
    if not c.need("Uptrend: price > 50-day > 200-day avg", r.Close > r.sma50 > r.sma200): return c.result()
    if not c.need(f"Within 3% of the 50-day high ({_p(trig)})", r.Close >= 0.97 * trig): return c.result()
    broke = r.Close > trig
    if broke:
        if not c.need("Breakout not over-extended (< 4% above)", r.Close <= trig * 1.04): return c.result()
        if not c.need(f"Breakout volume ≥ 1.3x (now {r.rel_vol:.1f}x)", r.rel_vol >= 1.3): return c.result()
    elif not c.need(f"Volume at least normal (now {r.rel_vol:.1f}x)", r.rel_vol >= 1.0):
        return c.result()
    entry, status = (r.Close, "Triggered today") if broke else (trig * 1.002, "Buy above")
    return c.result(lambda: _plan("breakout", r, entry, max(r.lo10, entry - 2 * r.atr), status, rs, seg))


def ev_pullback(r, rs, seg, full=False):
    c = _Checks(full)
    if not c.need("Strong uptrend: 20d > 50d > 200d avg", r.sma20 > r.sma50 > r.sma200): return c.result()
    if not c.need("Price above the 50-day avg", r.Close > r.sma50): return c.result()
    if not c.need("Up over 3 months", r.ret63 > 0): return c.result()
    if not c.need(f"RSI between 38 and 60 (now {r.rsi:.0f})", 38 <= r.rsi <= 60): return c.result()
    if not c.need(f"Dipped to the 21-day EMA ({_p(r.ema21)}) in the last 5 days", r.lo5 <= r.ema21 * 1.01): return c.result()
    if not c.need("Holding the 21-day EMA", r.Close >= r.ema21 * 0.98): return c.result()
    entry = r.High * 1.002
    return c.result(lambda: _plan("pullback", r, entry, min(r.lo5, r.sma50) - 0.25 * r.atr, "Buy above", rs, seg))


def ev_momentum(r, rs, seg, full=False):
    c = _Checks(full)
    if not c.need(f"Top 15% relative strength (now {rs * 100:.0f})", rs >= 0.85): return c.result()
    if not c.need("All averages stacked: price > 20d > 50d > 200d", r.Close > r.sma20 > r.sma50 > r.sma200): return c.result()
    if not c.need(f"Within 7% of the 52-week high ({_p(r.hi252)})", r.Close >= 0.93 * r.hi252): return c.result()
    if not c.need(f"Not overbought: RSI < 78 (now {r.rsi:.0f})", r.rsi < 78): return c.result()
    if not c.need("Up over the last month", r.ret21 > 0): return c.result()
    entry = r.High * 1.002
    stop = min(entry - 0.5 * r.atr, max(entry - 2 * r.atr, r.sma20 - 0.5 * r.atr))
    return c.result(lambda: _plan("momentum", r, entry, stop, "Buy above", rs, seg))


# ---------------- book strategies ----------------
def ev_minervini(r, rs, seg, full=False):
    c = _Checks(full)
    if not c.need("Price above the 150-day and 200-day avg", r.Close > r.sma150 and r.Close > r.sma200): return c.result()
    if not c.need("150-day avg above the 200-day avg", r.sma150 > r.sma200): return c.result()
    if not c.need("200-day avg rising for at least a month", r.sma200_up): return c.result()
    if not c.need("50-day avg above the 150 and 200-day", r.sma50 > r.sma150 and r.sma50 > r.sma200): return c.result()
    if not c.need("Price above the 50-day avg", r.Close > r.sma50): return c.result()
    if not c.need(f"At least 30% above the 52-week low ({_p(r.lo252)})", r.Close >= 1.3 * r.lo252): return c.result()
    if not c.need(f"Within 25% of the 52-week high ({_p(r.hi252)})", r.Close >= 0.75 * r.hi252): return c.result()
    if not c.need(f"Relative strength in the top 30% (now {rs * 100:.0f})", rs >= 0.70): return c.result()
    if not c.need("Volatility contracting (ATR down 15%+ in a month, or a tight range)",
                  r.atr <= 0.85 * r.atr_prev20 or r.bb_width_rank <= 0.3): return c.result()
    pivot = r.hi15_prev
    if not c.need(f"Within 5% below the pivot ({_p(pivot)})", 0.95 * pivot <= r.Close <= pivot * 1.02): return c.result()
    entry = max(pivot * 1.002, r.Close) if r.Close > pivot else pivot * 1.002
    status = "Triggered today" if r.Close > pivot else "Buy above"
    return c.result(lambda: _plan("minervini", r, entry, max(r.lo10, entry * 0.92), status, rs, seg))


def ev_oneil(r, rs, seg, full=False):
    c = _Checks(full)
    top, low = r.hi35_prev, r.lo35_prev
    depth = (top - low) / top if top and not _nan(top) and not _nan(low) else float("nan")
    if not c.need("Uptrend: price above the 50 and 200-day avg", r.Close > r.sma50 and r.Close > r.sma200): return c.result()
    if not c.need(f"7-week base no deeper than 25% (now {depth * 100:.0f}%)" if not _nan(depth) else "7-week base",
                  depth <= 0.25): return c.result()
    if not c.need("Base high within 15% of the 52-week high", top >= 0.85 * r.hi252): return c.result()
    broke = r.Close > top
    if not c.need(f"At or just through the base high ({_p(top)}), not extended", 0.95 * top <= r.Close <= top * 1.05):
        return c.result()
    if broke and not c.need(f"Breakout volume ≥ 1.4x average (now {r.rel_vol:.1f}x)", r.rel_vol >= 1.4): return c.result()
    entry, status = (r.Close, "Triggered today") if broke else (top * 1.002, "Buy above")
    return c.result(lambda: _plan("oneil", r, entry, max(entry * 0.925, r.lo10), status, rs, seg))


def ev_darvas(r, rs, seg, full=False):
    c = _Checks(full)
    top, floor = r.hi10_prev, r.lo10_prev
    height = (top - floor) / top if not _nan(top) and not _nan(floor) and top else float("nan")
    if not c.need(f"Near the 52-week high (within 10% of {_p(r.hi252)})", r.Close >= 0.90 * r.hi252): return c.result()
    if not c.need("Box top not exceeded for 3+ days", r.hi10_age >= 3): return c.result()
    if not c.need(f"Tight box (height under 12%, now {height * 100:.0f}%)" if not _nan(height) else "Tight box",
                  height <= 0.12): return c.result()
    broke = r.Close > top
    if not c.need(f"At or clearing the box top ({_p(top)})", r.Close >= 0.97 * top and r.Close <= top * 1.04): return c.result()
    entry, status = (r.Close, "Triggered today") if broke else (top * 1.002, "Buy above")
    return c.result(lambda: _plan("darvas", r, entry, floor * 0.995, status, rs, seg))


def ev_weinstein(r, rs, seg, full=False):
    c, top = _Checks(full), r.hi50_prev
    if not c.need("30-week (150-day) avg turned up", r.sma150_up): return c.result()
    if not c.need("Price above the 30-week avg", r.Close > r.sma150): return c.result()
    if not c.need("Was below the 30-week avg in the last ~3 months (fresh Stage 2)", r.below150_recent == 1): return c.result()
    if not c.need(f"Breaking out of the base (50-day high {_p(top)})", 0.98 * top <= r.Close <= top * 1.05): return c.result()
    if not c.need(f"Volume rising (≥ 1.2x, now {r.rel_vol:.1f}x)", r.rel_vol >= 1.2): return c.result()
    entry, status = (r.Close, "Triggered today") if r.Close > top else (top * 1.002, "Buy above")
    return c.result(lambda: _plan("weinstein", r, entry, min(r.lo20_prev, r.sma150 * 0.98), status, rs, seg))


def ev_turtle(r, rs, seg, full=False):
    c, top = _Checks(full), r.hi55_prev
    if not c.need(f"At or through the 55-day high ({_p(top)})", r.Close >= 0.99 * top): return c.result()
    if not c.need("Not more than 1 ATR past the breakout", r.Close <= top + r.atr): return c.result()
    entry, status = (r.Close, "Triggered today") if r.Close > top else (top * 1.002, "Buy above")
    return c.result(lambda: _plan("turtle", r, entry, entry - 2 * r.atr, status, rs, seg))


def ev_holygrail(r, rs, seg, full=False):
    c = _Checks(full)
    if not c.need(f"Strong trend: ADX above 30 (now {r.adx:.0f})", r.adx > 30): return c.result()
    if not c.need("Trend is up: +DI above -DI", r.plus_di > r.minus_di): return c.result()
    if not c.need("Price above the 50-day avg", r.Close > r.sma50): return c.result()
    if not c.need(f"Pulled back to touch the 20-day EMA ({_p(r.ema20)})", r.Low <= r.ema20 * 1.005): return c.result()
    if not c.need("Closed near or above the 20-day EMA", r.Close >= r.ema20 * 0.985): return c.result()
    entry = r.High * 1.002
    swing_high = r.hi20_prev
    return c.result(lambda: _plan("holygrail", r, entry, min(r.Low, r.lo5) - 0.1 * r.atr, "Buy above", rs, seg,
                                  t1=swing_high))


def ev_rsi2(r, rs, seg, full=False):
    c = _Checks(full)
    if not c.need("Long-term uptrend: above the 200-day avg", r.Close > r.sma200): return c.result()
    if not c.need(f"Sharp dip: RSI(2) below 10 (now {r.rsi2:.0f})", r.rsi2 < 10): return c.result()
    if not c.need("Below the 5-day avg (room to snap back)", r.Close < r.sma5): return c.result()
    return c.result(lambda: _plan("rsi2", r, r.Close, r.Close - 2.5 * r.atr, "Buy at close", rs, seg,
                                  t1=r.sma5, entry_at_close=True))


EVALUATORS = {"breakout": ev_breakout, "pullback": ev_pullback, "momentum": ev_momentum,
              "minervini": ev_minervini, "oneil": ev_oneil, "darvas": ev_darvas, "weinstein": ev_weinstein,
              "turtle": ev_turtle, "holygrail": ev_holygrail, "rsi2": ev_rsi2}


def _as_check(ev):
    def check(r, rs, seg):
        res = ev(r, rs, seg)
        return res["plan"] if res["qualifies"] else None
    return check


CHECKS = {k: _as_check(ev) for k, ev in EVALUATORS.items()}


def playbook(r, rs: float, segment: str) -> list[dict]:
    """Every strategy for one stock: which conditions pass, and the levels each rule would use."""
    out = []
    for key, ev in EVALUATORS.items():
        res = ev(r, rs, segment, full=True)
        meta = STRATEGIES[key]
        out.append({"strategy": key, "label": meta["label"], "book": meta["book"], "author": meta["author"],
                    "all_conditions_met": all(ok for _, ok in res["conds"]),
                    "qualifies": res["qualifies"], "met": sum(ok for _, ok in res["conds"]), "total": len(res["conds"]),
                    "conds": [{"label": l, "ok": ok} for l, ok in res["conds"]], "plan": res["plan"],
                    "exit_rule": EXIT_TEXT[meta["exit"]]})
    out.sort(key=lambda x: (not x["qualifies"], -(x["met"] / max(x["total"], 1))))
    return out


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
    f = lambda x, n=4: round(float(x), n)   # plain Python floats: the indicator frames are float32
    return {
        "price": f(r.Close), "pnl_pct": f((r.Close / entry - 1) * 100, 2), "r_multiple": f(r_mult, 2),
        "stop": f(stop), "suggested_stop": f(min(trail, r.Close * 0.999)),
        "sma20": f(r.sma20), "sma50": f(r.sma50), "rsi": f(r.rsi, 1),
        "action": action, "signals": signals or [{"level": "HOLD", "text": "Trend intact, no exit signal"}],
    }

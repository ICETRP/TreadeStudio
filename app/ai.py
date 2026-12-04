"""AI commentary. The model only explains numbers the scanner computed; it never invents levels."""
import json

from . import data, llm, strategies

GUARDRAILS = """Rules you must follow:
- Use ONLY the numbers given. Never invent prices, levels, earnings dates, ratings or statistics.
- Do not change the entry, stop-loss or targets; you may comment on whether they look tight or wide.
- No guarantees, no "will go up". Speak in probabilities and conditions ("if it holds X...").
- Always mention the main risk. This is research for a human, not financial advice.
- "grade" and "odds" come from similar past setups: A = clearly profitable history, B = profitable, C = break-even,
  D = lost money. "avg_r" is average profit per trade in multiples of the amount risked. Small "trades" counts mean
  low confidence: say so. Never present odds as a guarantee.
- "boosters" (hot sector, volume surge, near 52-week high) improved results in past testing; "weak_sector" hurt.
  If "earnings.days" is 0-10, warn that the report can gap past the stop. If the strategy edge is "Cold", say so
  and recommend smaller size.
- Be concise and plain-English. Use short headings and bullets.
- Finish with a short "Mindset" section in the spirit of Mark Douglas's "Trading in the Zone", in your own words
  (never quote the book): think in probabilities over a series of trades, pre-accept the defined risk (the stop),
  you don't need to know what happens next, every trade is independent, and no setup / no edge means no trade.
  Tie it to this situation's numbers (grade, odds, risk, market condition)."""

BRIEF_SYSTEM = f"""You are a disciplined US equity market strategist writing a 1-minute morning brief for a swing trader.
{GUARDRAILS}
Structure: Market regime (2 lines) / Where the strength is (by cap segment and sector) / What to favour and what to
avoid today / Setups worth watching (only grade A or B, with exact levels and their odds; if there are none, say that
waiting is reasonable) / Risk notes."""

EXPLAIN_SYSTEM = f"""You are a disciplined swing-trading coach explaining one rule-based trade setup to a trader.
{GUARDRAILS}
Structure: Grade and historical odds in one line / Why it was flagged / The plan (entry, stop, targets exactly as given, and what invalidates it) /
How this strategy has done in backtest for this segment (use the stats given; say plainly if the edge is weak) /
What to watch (volume, market regime, news) / Main risks."""


def brief(scan: dict) -> str:
    pulse = {seg: {k: v for k, v in p.items() if k != "spark"} for seg, p in scan["pulse"].items()}
    top = [{k: s[k] for k in ("ticker", "name", "segment", "sector", "strategy", "status", "grade", "odds", "price",
                              "entry", "stop", "t1", "t2", "risk_pct", "rs_rank")} for s in scan["setups"][:15]]
    payload = {"data_as_of": scan["data_as_of"], "regime": scan["regime"], "segments": pulse,
               "top_setups_sorted_by_historical_odds": top, "what_mattered_in_past_year": scan.get("edge_factors"),
               "strategy_edge_lately": scan.get("edge_health"),
               "backtest_by_strategy_and_segment": scan["backtest"]}
    return llm.chat(BRIEF_SYSTEM, "Write today's brief from this scan:\n" + json.dumps(payload, default=str))


def explain(scan: dict, ticker: str, strategy: str) -> str:
    setup = next((s for s in scan["setups"] if s["ticker"] == ticker and s["strategy"] == strategy), None)
    if not setup:
        raise ValueError(f"No {strategy} setup for {ticker} in the latest scan.")
    payload = {
        "setup": setup,
        "strategy_rule": strategies.STRATEGIES[strategy]["rule"],
        "exit_rule": setup.get("exit_rule"),
        "strategy_source": {k: strategies.STRATEGIES[strategy].get(k) for k in ("label", "book", "author")},
        "backtest_this_strategy_in_segment": scan["backtest"].get(f"{strategy}|{setup['segment']}"),
        "segment_trend": {k: v for k, v in scan["pulse"].get(setup["segment"], {}).items() if k != "spark"},
        "market_regime": scan["regime"],
        "recent_headlines": data.recent_news(ticker),
    }
    return llm.chat(EXPLAIN_SYSTEM, f"Explain this setup for {ticker}:\n" + json.dumps(payload, default=str))


def exit_review(ticker: str, position: dict, advice: dict) -> str:
    system = f"""You are a swing-trading coach reviewing an open position. {GUARDRAILS}
Structure: Status in one line / What the signals say / Suggested stop management (use the suggested stop given) /
Hold, tighten or exit, and what would change your mind."""
    payload = {"ticker": ticker, "position": position, "signals": advice, "recent_headlines": data.recent_news(ticker)}
    return llm.chat(system, "Review this position:\n" + json.dumps(payload, default=str))


ANALYZE_SYSTEM = f"""You are a disciplined swing-trading coach giving a quick, plain-English read on one stock.
{GUARDRAILS}
Structure: Verdict in one line (is there a rule-based setup today, its grade and odds, or "no setup") /
Trend and momentum (use the numbers) / Levels to watch (use "levels" and any setup's entry/stop/targets exactly) /
What would make it a better or worse trade / Main risks (include market condition and recent headlines if relevant)."""


def analyze_one(result: dict, market_up: bool) -> str:
    payload = {**result, "market_above_50d_avg": market_up, "recent_headlines": data.recent_news(result["ticker"])}
    return llm.chat(ANALYZE_SYSTEM, f"Give your read on {result['ticker']}:\n" + json.dumps(payload, default=str))

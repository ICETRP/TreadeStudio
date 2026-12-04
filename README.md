# Trading Agent (US stocks)

Research dashboard: trend by cap segment, rule-based setups with entry / stop-loss / targets / position size,
exit signals for your positions, and an AI (GitHub Copilot or ChatGPT) that explains it all.
**It never places trades and is not financial advice.**

## Start
```bat
setup.bat     (once)
run.bat       -> http://localhost:8020
```
Then click **Run scan** (about 40 s; prices are cached for the day).

## How it works
| Part | Who computes it |
|---|---|
| Segment trend, breadth, sectors, movers | Python, from Yahoo daily prices |
| Setups: entry, stop-loss, T1 (1.5R), T2 (3R), shares | Python rules in `app/strategies.py` |
| Backtest win rate / profit factor per strategy & segment | Python, last ~12 months |
| Market brief, "Explain" on a setup, "AI review" of a position | The LLM, given only the computed numbers |

**Universe:** all US stocks from Nasdaq's screener (~5,400 after removing warrants/units/preferreds), split into
Large (≥ $10B), Mid ($2–10B), Small ($300M–2B, price ≥ $5) and Penny (price $0.50–5, ≥ $2M daily dollar volume).
The most liquid 150/150/150/100 are scanned (change with `SCAN_*` in `.env`).

**Trend score (0–100) per segment:** 35% share above 50-day avg + 20% above 200-day + 25% median 1-month return
+ 20% new highs vs new lows. Hot ≥ 65, Warming ≥ 55, Neutral ≥ 45, Cooling ≥ 35, else Cold.

**Strategies:** Breakout (50-day high after a squeeze or on volume), Pullback to trend (dip to 21-EMA in a stacked
uptrend), Momentum leader (top-15% relative strength near 52-week highs). Rules are shown in the Backtest tab.

**Book strategies** (the authors' published ideas re-expressed as daily-bar rules in our own words; no
fundamentals checked). Each is backtested with its own exit:
| Strategy | Source | Exit | Past year avg R (1st / 2nd half) |
|---|---|---|---|
| Trend Template + VCP | Mark Minervini, *Trade Like a Stock Market Wizard* | 1.5R / 3R | +0.01 (+0.20 / −0.20) |
| Base breakout (CAN SLIM) | William J. O'Neil, *How to Make Money in Stocks* | 1.5R / 3R | +0.04 (+0.19 / −0.11) |
| Darvas box | Nicolas Darvas, *How I Made $2,000,000 in the Stock Market* | trail 10-day low | +0.09 (+0.21 / −0.04) |
| Stage 2 breakout | Stan Weinstein, *Secrets for Profiting in Bull and Bear Markets* | close < 30-week avg | +0.14 (+0.18 / +0.10) |
| 55-day breakout | Curtis Faith, *Way of the Turtle* | trail 20-day low | +0.21 (+0.56 / −0.13) |
| Holy Grail pullback | Linda Bradford Raschke & Laurence Connors, *Street Smarts* | 1.5R / 3R | −0.03 (−0.08 / +0.02) |
| RSI(2) pullback | Larry Connors & Cesar Alvarez, *Short Term Trading Strategies That Work* | close > 5-day avg | +0.05 (+0.06 / +0.05), 66% win |
Search shows a **strategy playbook** for any stock: all 10 rules, each condition passed/failed, and the entry,
stop, targets/exit and historical odds each rule would use ("plan if it qualifies" when not all conditions pass).

**Grades & historical odds (how to pick):** every past signal of the last ~12 months is simulated and tagged with
its conditions: strategy, segment, market (SPY above/below 50-day avg), volume (<1x, 1–1.5x, >1.5x) and stop size
(≤3%, 3–6%, >6%). Each live setup gets the win %, average R and % reaching Target 2 of the most similar past
setups (at least 30 trades; broader groups are used when there are fewer). Grade: **A** avg ≥ +0.15R,
**B** ≥ +0.07R, **C** ≥ 0, **D** lost money, **?** too few trades. Setups are sorted by these odds and the Setups tab
shows A–B by default. Confidence: low < 50 similar trades, medium < 100, high ≥ 100.
What mattered most in testing: market above its 50-day average and above-average volume; the old "score" did not
separate winners from losers, so it is no longer used for ranking.

**Research behind the boosters (Dec 2026, 8,213 simulated trades on 1,050 stocks, split into two halves of the year):**
| Filter | 1st half | 2nd half | Used as |
|---|---|---|---|
| Baseline | +0.11R | −0.07R | — |
| Sector in top 30% (1M) | +0.24R | −0.04R | 🔥 Hot sector badge |
| Sector in bottom 30% | −0.06R | −0.11R | ⚠ Weak sector badge |
| Relative volume > 1.5x | +0.22R | −0.04R | 📊 Volume badge |
| Market up + near 52w high + volume | +0.25R | +0.01R | 🏔 Near-high badge |
| Quiet squeeze breakouts (volume < 1x) | +0.03R | −0.07R | removed from the breakout rule |
| Market above 50d / tight stops | mixed | mixed | not used as filters |
No filter turned the losing second half (Aug–Nov 2026: about −0.22R per trade in the last 3 months) into a
winner, so the app also shows **Strategy edge lately** (signals entered 30–90 days ago): Working / Mixed / Cold,
and suggests 1.0x / 0.75x / 0.5x your normal risk. Earnings dates come from Yahoo; a 📅 badge turns red within
10 days, and the Setups tab can hide those.

**Exit signals (Watchlist):** stop hit, close below 50-day avg (exit) / 20-day avg (tighten), 1.5R and 3R reached,
RSI > 75, MACD turning down, heavy-volume down day. Suggests a trailing stop that never goes below breakeven after 1.5R.

## Automatic scans
Setups come from the latest scan, so they only change when a scan runs. The server now scans by itself:
- on startup, if the results are older than the latest completed session;
- every weekday after 16:20 New York time (fresh downloads, so the final daily bar is used).
At most one automatic run of each kind per day (US holidays are not on the calendar, so nothing loops).
The page shows a yellow "these setups are from the close of …" warning when results are old, and reloads by
itself when a newer scan finishes. Set `AUTO_SCAN=0` to turn this off. Clicking **Run scan** still works anytime.

## Live prices (every 10 s)
- The header shows SPY live; Setups and Watchlist update price, today's change, distance to entry
  ("✓ Entry reached" / "Below stop: skip") and live P/L and R. Toggle with **Live prices (10s)**.
- Only stocks on screen are refreshed (max 60 setups + your watchlist), one shared server request every ~8 s
  however many tabs are open; paused when the browser tab is hidden and slowed to 60 s when the market is closed.
- Source: Yahoo 1-minute bars incl. pre-market and after-hours. Free data: can lag 1–2 minutes and has no
  official real-time guarantee; illiquid names may show the last trade from minutes earlier. Use your broker's
  quote before placing an order. Entry/stop levels themselves still come from the end-of-day scan.

## Ticker search (any US stock)
Type one or more tickers in the header (comma/space separated, up to 20; autocomplete from ~5,400 US stocks),
e.g. `AAPL, TSLA NVDA`. Each stock gets a card: segment, trend (vs 20/50/200-day averages), 1W–6M returns,
RSI, relative strength vs its segment, ATR, 52-week position, any setup triggering today with its grade, odds,
entry/stop/targets and share size, or "levels to watch" when there is no setup. Buttons: Chart, AI analysis,
+ Watch. Prices update live. Grades use the past trades saved by the last scan (`data/trades.json`).

## Trading in the Zone mindset
Concepts from Mark Douglas's *Trading in the Zone*, paraphrased (no quotes from the book), computed from each
setup's own numbers:
- Market Pulse: a daily mindset reminder (adjusted for market condition) and the five core beliefs.
- Setups (🧠 Mindset), search cards and the chart window: "think in a series" (expected winners/losers in 20
  similar trades from the historical odds), pre-accepting the risk in dollars (1R at your account and risk %),
  what the grade means for your edge, don't-chase / let-the-market-come-to-you, market and penny-stock notes,
  and a 5-point pre-trade checklist.
- Watchlist: a mindset line for each HOLD / TIGHTEN / TAKE PROFIT / EXIT action.
- AI answers end with a short "Mindset" section tied to the situation.

## ⚡ Live chart (real-time 5-second candles)
In any chart click **⚡ Live**. Candles are built on the server from every real-time trade on Alpaca's free IEX
stream (websocket) and pushed to the browser twice a second (Server-Sent Events). Switch **5s / 15s / 1m**;
the chart opens with the most recent ~20,000 trades as history and shows a countdown to the next candle, the
last trade time and the stock's setup lines.
- Needs `ALPACA_API_KEY` / `ALPACA_API_SECRET` (free Alpaca account; the "market data" keys). Alpaca's REST
  price API is 15-min delayed on the free plan, but this **stream is real-time**.
- IEX is one exchange (~2-3% of US volume): prices track the market closely; volume shown is IEX volume only.
- The free plan allows **one stream connection per key**: if the local app and Render both stream with the same
  key at the same time, one shows "connection limit exceeded". Use separate keys, or stream from one place.
- Without keys it falls back to approximate candles from Yahoo price snapshots (clearly labelled).

## Charts
Click any ticker (or **📈 Chart**) on Setups, Watchlist or Market Pulse. Same look as Claude_Algo's chart
(TradingView Lightweight Charts v4.1.3, Apache-2.0, bundled in `app/static/vendor/`):
- Ranges: 1D (5-min), 5D (15-min), 1M, 3M, 6M, **1Y (default)**, 2Y daily; the last choice is remembered.
- Candles + volume, EMA20, EMA50, SMA200 (daily), Bollinger (20, 2σ), Fibonacci 38/50/62% of the last 90 bars,
  resistance (prior 50-bar high), and a 1-month projection cone (EMA20 drift ± ATR·√time; a guide, not a forecast).
- This app's levels: the setup's Entry / Stop / T1 / T2 and grade, and your watchlist entry/stop.
- "Chart read" BUY/HOLD/SELL: the same mechanical rules as Claude_Algo (trend, 10-bar momentum, Bollinger,
  distance to resistance). It is separate from the grade, which is based on historical odds.
- On daily ranges the last candle updates with the 10-second live prices.

## AI
- `LLM_PROVIDER=copilot` + `COPILOT_GITHUB_TOKEN` (fine-grained token, *Copilot Requests*). Pick the model in the header.
- `LLM_PROVIDER=openai` + `OPENAI_API_KEY` for ChatGPT models (API billing, separate from ChatGPT Plus).

## Limits
- End-of-day data (Yahoo, unofficial). Levels are for the next session; check your broker's live chart.
- Backtests ignore commissions, slippage and gaps beyond the next open; small samples for pennies.
- Penny stocks are flagged high-risk: wide spreads, manipulation and gaps through stops are common.

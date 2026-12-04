"""Real-time 5-second candles from Alpaca's free IEX trade stream (websocket), pushed to browsers over SSE.

One shared websocket for the whole server (Alpaca's free plan allows one connection per key). It subscribes only
to tickers someone is watching, builds 5-second OHLCV candles from every trade, and backfills recent trades from
Alpaca's REST API so a chart opens with history. IEX is a single exchange (~2-3% of US volume): prices track the
market closely, but volume is IEX volume only.
"""
import asyncio
import calendar
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import requests

from . import data

STREAM_URL = "wss://stream.data.alpaca.markets/v2/iex"
TRADES_URL = "https://data.alpaca.markets/v2/stocks/{sym}/trades"
BUCKET = 5                 # seconds per base candle
KEEP = 2880                # base candles kept per ticker (~4 hours)
BACKFILL_TRADES = 20000    # most recent trades loaded when a ticker is first opened
FLUSH_EVERY = 0.5          # seconds between pushes to browsers
IDLE_DISCONNECT = 300      # close the websocket after 5 min with no viewers


def _keys() -> tuple[str, str]:
    return os.getenv("ALPACA_API_KEY", "").strip(), os.getenv("ALPACA_API_SECRET", "").strip()


def available() -> bool:
    return all(_keys())


_sec_cache: dict[str, int] = {}


def _epoch(ts: str) -> float:
    """RFC 3339 with nanoseconds ('2026-12-04T14:41:38.217023086Z') -> epoch seconds."""
    base, _, frac = ts.rstrip("Z").partition(".")
    sec = _sec_cache.get(base)
    if sec is None:
        if len(_sec_cache) > 5000:
            _sec_cache.clear()
        sec = _sec_cache[base] = calendar.timegm(time.strptime(base[:19], "%Y-%m-%dT%H:%M:%S"))
    return sec + (float("0." + frac) if frac else 0.0)


def _display_time(bucket: int) -> int:
    """Chart time: the library shows timestamps as UTC, so shift to New York wall-clock time."""
    off = datetime.fromtimestamp(bucket, tz=timezone.utc).astimezone(data._NY).utcoffset()
    return bucket + int(off.total_seconds())


class Hub:
    def __init__(self):
        self.candles: dict[str, dict[int, list]] = defaultdict(dict)  # sym -> bucket -> [o,h,l,c,v,last_ts]
        self.clients: dict[str, set] = defaultdict(set)
        self.dirty: dict[str, set] = defaultdict(set)
        self.backfilled: dict[str, float] = {}
        self.subscribed: set[str] = set()
        self.ws = None
        self.task = None
        self.flusher = None
        self.status = "idle"
        self.last_trade: dict[str, float] = {}
        self.last_viewer = time.time()

    # ---------- candles ----------
    def add_trade(self, sym: str, price: float, size: float, ts: float):
        b = int(ts // BUCKET * BUCKET)
        cs = self.candles[sym]
        c = cs.get(b)
        if c is None:
            cs[b] = [price, price, price, price, size, ts]
            if len(cs) > KEEP:
                for old in sorted(cs)[: len(cs) - KEEP]:
                    del cs[old]
        else:
            c[1], c[2] = max(c[1], price), min(c[2], price)
            if ts >= c[5]:
                c[3], c[5] = price, ts
            c[4] += size
        self.dirty[sym].add(b)
        self.last_trade[sym] = max(self.last_trade.get(sym, 0), ts)

    def _fmt(self, b: int, c: list) -> dict:
        return {"time": _display_time(b), "open": c[0], "high": c[1], "low": c[2], "close": c[3], "volume": c[4]}

    def snapshot(self, sym: str) -> list[dict]:
        cs = self.candles.get(sym, {})
        return [self._fmt(b, cs[b]) for b in sorted(cs)]

    # ---------- history ----------
    def backfill(self, sym: str):
        """Load the most recent IEX trades (works outside market hours too: shows the last session's tail)."""
        key, secret = _keys()
        headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        start = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat().replace("+00:00", "Z")
        trades, token = [], None
        while len(trades) < BACKFILL_TRADES:
            params = {"feed": "iex", "start": start, "limit": 10000, "sort": "desc"}
            if token:
                params["page_token"] = token
            r = requests.get(TRADES_URL.format(sym=sym), headers=headers, params=params, timeout=20)
            r.raise_for_status()
            j = r.json()
            trades += j.get("trades") or []
            token = j.get("next_page_token")
            if not token:
                break
        last = 0.0
        for t in reversed(trades):          # oldest first
            ts = _epoch(t["t"])
            self.add_trade(sym, float(t["p"]), float(t["s"]), ts)
            last = max(last, ts)
        self.dirty[sym].clear()
        self.backfilled[sym] = last

    # ---------- viewers ----------
    async def register(self, sym: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.clients[sym].add(q)
        self.last_viewer = time.time()
        if sym not in self.backfilled:
            try:
                await asyncio.to_thread(self.backfill, sym)
            except Exception as e:
                self.status = f"history unavailable: {e}"
                self.backfilled[sym] = 0.0
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run())
        if self.flusher is None or self.flusher.done():
            self.flusher = asyncio.create_task(self._flush_loop())
        await self._sync_subscriptions()
        return q

    async def unregister(self, sym: str, q: asyncio.Queue):
        self.clients[sym].discard(q)
        self.last_viewer = time.time()
        await self._sync_subscriptions()

    async def _sync_subscriptions(self):
        if self.ws is None:
            return
        wanted = {s for s, qs in self.clients.items() if qs}
        add, drop = wanted - self.subscribed, self.subscribed - wanted
        try:
            if add:
                await self.ws.send(json.dumps({"action": "subscribe", "trades": sorted(add)}))
            if drop:
                await self.ws.send(json.dumps({"action": "unsubscribe", "trades": sorted(drop)}))
            self.subscribed = (self.subscribed | add) - drop
        except Exception:
            pass

    # ---------- websocket ----------
    async def _run(self):
        import websockets

        key, secret = _keys()
        while any(self.clients.values()) or time.time() - self.last_viewer < IDLE_DISCONNECT:
            try:
                async with websockets.connect(STREAM_URL, ping_interval=20, open_timeout=15) as ws:
                    await ws.recv()  # [{"T":"success","msg":"connected"}]
                    await ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))
                    auth = json.loads(await ws.recv())
                    if not any(m.get("msg") == "authenticated" for m in auth):
                        self.status = f"Alpaca refused the connection: {auth}"
                        await asyncio.sleep(30)
                        continue
                    self.ws, self.subscribed, self.status = ws, set(), "live"
                    await self._sync_subscriptions()
                    async for raw in ws:
                        for m in json.loads(raw):
                            kind = m.get("T")
                            if kind == "t":
                                ts = _epoch(m["t"])
                                if ts > self.backfilled.get(m["S"], 0):   # skip trades already loaded by backfill
                                    self.add_trade(m["S"], float(m["p"]), float(m["s"]), ts)
                            elif kind == "error":
                                # e.g. 406 "connection limit exceeded" when another app uses the same key
                                self.status = f"Alpaca: {m.get('msg')} ({m.get('code')})"
                        if not any(self.clients.values()) and time.time() - self.last_viewer > IDLE_DISCONNECT:
                            break
            except Exception as e:
                self.status = f"reconnecting ({type(e).__name__})"
                await asyncio.sleep(3)
            finally:
                self.ws = None
        self.status = "idle"

    async def _flush_loop(self):
        while True:
            await asyncio.sleep(FLUSH_EVERY)
            for sym in list(self.dirty):
                buckets = self.dirty[sym]
                if not buckets:
                    continue
                cs = self.candles[sym]
                msgs = [{"type": "candle", "c": self._fmt(b, cs[b])} for b in sorted(buckets) if b in cs]
                buckets.clear()
                for q in list(self.clients.get(sym, ())):
                    for m in msgs:
                        try:
                            q.put_nowait(m)
                        except asyncio.QueueFull:
                            break
            if self.task is not None and self.task.done() and not any(self.clients.values()):
                return


hub = Hub()

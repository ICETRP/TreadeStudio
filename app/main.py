import base64
import json
import os
import re
import secrets
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import ai, analyze, charts, config, data, live, llm, scanner, strategies

app = FastAPI(title="Trading Agent")


@app.on_event("startup")
def _start_auto_scans():
    if os.getenv("AUTO_SCAN", "1") != "0":
        threading.Thread(target=scanner.auto_scan_loop, daemon=True).start()
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

APP_USERNAME = os.getenv("APP_USERNAME", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
WATCHLIST = config.DATA_DIR / "watchlist.json"
_wl_lock = threading.Lock()
_TICKER = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")


@app.middleware("http")
async def basic_auth(request: Request, call_next):
    """Optional login locally (set APP_PASSWORD); mandatory when hosted."""
    if request.url.path == "/api/health":
        return await call_next(request)
    if not APP_PASSWORD:
        if os.getenv("RENDER"):  # hosted without a password: refuse rather than expose the app and the AI quota
            return Response("APP_PASSWORD is not set on this server. Add it in Render > Environment.", status_code=503)
        return await call_next(request)
    header = request.headers.get("authorization", "")
    if header.lower().startswith("basic "):
        try:
            user, _, pwd = base64.b64decode(header[6:]).decode("utf-8").partition(":")
            if secrets.compare_digest(user, APP_USERNAME) and secrets.compare_digest(pwd, APP_PASSWORD):
                return await call_next(request)
        except Exception:
            pass
    return Response("Login required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="Trading Agent"'})


@app.middleware("http")
async def model_choice(request: Request, call_next):
    llm.set_request_model(request.headers.get("x-llm-model"))
    return await call_next(request)


def _ai(fn, *args):
    try:
        return {"text": fn(*args)}
    except llm.LLMError as e:
        raise HTTPException(502, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


def _scan_or_409() -> dict:
    scan = scanner.latest()
    if not scan:
        raise HTTPException(409, "Run a scan first.")
    return scan


@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/models")
def models():
    try:
        return {"provider": config.LLM_PROVIDER, "default": config.LLM_MODEL, "models": llm.available_models()}
    except llm.LLMError as e:
        raise HTTPException(502, str(e))


@app.get("/api/settings")
def settings():
    return {"account": config.DEFAULT_ACCOUNT, "risk_pct": config.DEFAULT_RISK_PCT,
            "t1_r": strategies.T1_R, "t2_r": strategies.T2_R}


# ---- scan ----
@app.post("/api/scan")
def start_scan(force: bool = False):
    accepted = scanner.start(force=force)
    return {**scanner.status(), "accepted": accepted}


@app.get("/api/scan/status")
def scan_status():
    return {**scanner.status(), **scanner.freshness()}


@app.get("/api/scan")
def scan_result():
    return scanner.latest() or {}


# ---- live prices (UI polls every 10 s; server caches ~8 s so many tabs = one Yahoo call) ----
@app.get("/api/quotes")
def quotes(tickers: str = ""):
    wanted = [t for t in (x.strip().upper() for x in tickers.split(",")) if _TICKER.match(t)]
    if not wanted:
        return {"market": data.market_state(), "quotes": {}}
    try:
        q = data.live_quotes(wanted)
    except Exception as e:
        raise HTTPException(502, f"Live prices unavailable: {e}")
    return {"market": data.market_state(), "quotes": q}


# ---- search any ticker(s) ----
def _parse_tickers(raw: str) -> list[str]:
    parts = [x.strip().upper().replace(".", "-") for x in re.split(r"[\s,;]+", raw or "") if x.strip()]
    bad = [x for x in parts if not _TICKER.match(x)]
    if bad:
        raise HTTPException(400, f"Not a valid ticker: {', '.join(bad[:5])}")
    if not parts:
        raise HTTPException(400, "Type one or more tickers, e.g. AAPL, TSLA NVDA")
    return parts


@app.get("/api/analyze")
def analyze_tickers(tickers: str):
    return analyze.analyze(_parse_tickers(tickers))


@app.get("/api/universe")
def universe():
    return analyze.universe_list()


@app.post("/api/ai/analyze/{ticker}")
def ai_analyze(ticker: str):
    res = analyze.analyze(_parse_tickers(ticker))
    if not res["results"]:
        raise HTTPException(404, f"No price data for {ticker.upper()}")
    return _ai(ai.analyze_one, res["results"][0], res["market_up"])


# ---- live 5-second candles (Server-Sent Events) ----
@app.get("/api/live-status")
def live_status():
    return {"available": live.available(), "status": live.hub.status, "market": data.market_state()}


@app.get("/api/live/{ticker}")
async def live_candles(ticker: str, request: Request):
    import asyncio

    t = ticker.strip().upper()
    if not _TICKER.match(t):
        raise HTTPException(400, "Invalid ticker")
    if not live.available():
        raise HTTPException(503, "No Alpaca keys: live chart falls back to approximate prices")
    q = await live.hub.register(t)

    def sse(obj) -> str:
        return "data: " + json.dumps(obj) + "\n\n"

    async def events():
        try:
            yield sse({"type": "snapshot", "candles": live.hub.snapshot(t), "bucket": live.BUCKET,
                       "status": live.hub.status, "source": "Alpaca IEX real-time trades"})
            while not await request.is_disconnected():
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=10)
                except asyncio.TimeoutError:
                    yield sse({"type": "status", "status": live.hub.status, "last_trade": live.hub.last_trade.get(t)})
                    continue
                yield sse(msg)
        finally:
            await live.hub.unregister(t, q)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---- charts ----
@app.get("/api/chart/{ticker}")
def chart(ticker: str, range: str = charts.DEFAULT_RANGE):
    t = ticker.strip().upper()
    if not _TICKER.match(t):
        raise HTTPException(400, "Invalid ticker")
    try:
        return charts.chart_payload(t, range.lower())
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---- AI ----
class ExplainIn(BaseModel):
    ticker: str
    strategy: str


@app.post("/api/ai/brief")
def ai_brief():
    return _ai(ai.brief, _scan_or_409())


@app.post("/api/ai/explain")
def ai_explain(body: ExplainIn):
    if body.strategy not in strategies.STRATEGIES:
        raise HTTPException(400, "Unknown strategy")
    return _ai(ai.explain, _scan_or_409(), body.ticker.upper(), body.strategy)


# ---- watchlist / exits ----
class Position(BaseModel):
    ticker: str
    entry: float
    stop: float | None = None
    shares: float | None = None
    note: str = ""


def _load_wl() -> list[dict]:
    return json.loads(WATCHLIST.read_text(encoding="utf-8")) if WATCHLIST.exists() else []


def _save_wl(items: list[dict]) -> None:
    WATCHLIST.write_text(json.dumps(items, indent=2), encoding="utf-8")


@app.get("/api/watchlist")
def get_watchlist():
    return _load_wl()


@app.post("/api/watchlist")
def add_position(p: Position):
    t = p.ticker.strip().upper()
    if not _TICKER.match(t):
        raise HTTPException(400, "Ticker looks invalid (e.g. AAPL, BRK-B).")
    if p.entry <= 0 or (p.stop is not None and p.stop >= p.entry):
        raise HTTPException(400, "Entry must be > 0 and the stop below the entry.")
    with _wl_lock:
        items = [x for x in _load_wl() if x["ticker"] != t]
        items.append({**p.model_dump(), "ticker": t})
        _save_wl(items)
    return items


@app.delete("/api/watchlist/{ticker}")
def remove_position(ticker: str):
    with _wl_lock:
        items = [x for x in _load_wl() if x["ticker"] != ticker.upper()]
        _save_wl(items)
    return items


@app.get("/api/watchlist/check")
def check_watchlist():
    out = []
    for p in _load_wl():
        try:
            adv = strategies.exit_advice(scanner.frame_for(p["ticker"]), p["entry"], p.get("stop"))
            out.append({**p, **adv})
        except Exception as e:
            out.append({**p, "error": str(e)})
    return out


@app.post("/api/ai/review/{ticker}")
def ai_review(ticker: str):
    pos = next((x for x in _load_wl() if x["ticker"] == ticker.upper()), None)
    if not pos:
        raise HTTPException(404, "Not in watchlist")
    adv = strategies.exit_advice(scanner.frame_for(pos["ticker"]), pos["entry"], pos.get("stop"))
    return _ai(ai.exit_review, pos["ticker"], pos, adv)

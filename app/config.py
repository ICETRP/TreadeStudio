import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR / "data")
if not DATA_DIR.is_absolute():
    DATA_DIR = (BASE_DIR / DATA_DIR).resolve()
STATIC_DIR = BASE_DIR / "app" / "static"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---- AI (explains the numbers; never computes entries or stops) ----
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "copilot").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4000"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "180"))

# ---- Universe: how many stocks per segment are scanned (by liquidity) ----
SCAN_LARGE = int(os.getenv("SCAN_LARGE", "150"))
SCAN_MID = int(os.getenv("SCAN_MID", "150"))
SCAN_SMALL = int(os.getenv("SCAN_SMALL", "150"))
SCAN_PENNY = int(os.getenv("SCAN_PENNY", "100"))

# Segment rules (market cap in USD, price in USD)
LARGE_CAP_MIN = 10e9
MID_CAP_MIN = 2e9
SMALL_CAP_MIN = 300e6
PENNY_PRICE_MAX = 5.0
PENNY_PRICE_MIN = 0.50          # skip sub-50-cent shells
PENNY_MIN_DOLLAR_VOLUME = 2e6   # liquidity floor so stops can actually be executed

# ---- Risk defaults (editable in the UI) ----
DEFAULT_ACCOUNT = float(os.getenv("DEFAULT_ACCOUNT", "10000"))
DEFAULT_RISK_PCT = float(os.getenv("DEFAULT_RISK_PCT", "1.0"))

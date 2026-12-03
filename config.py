"""Central settings. Values come from environment variables or a local .env file."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader (KEY=VALUE lines) so we don't need python-dotenv."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")

# "gemini" = real model, "mock" = offline rule-based stand-in (for demos/tests without a key)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
MOCK_DELAY_SECONDS = float(os.getenv("MOCK_DELAY_SECONDS", "0.6"))

# Guardrails
SUPERVISOR_MAX_STEPS = int(os.getenv("SUPERVISOR_MAX_STEPS", "8"))
SPECIALIST_MAX_STEPS = int(os.getenv("SPECIALIST_MAX_STEPS", "4"))
MAX_BUDGET_RETRIES = int(os.getenv("MAX_BUDGET_RETRIES", "2"))

# Used when the customer does not say where they fly from
HOME_CITY = os.getenv("HOME_CITY", "Chennai")

PORT = int(os.getenv("PORT", "8000"))
DATA_DIR = BASE_DIR / "data"

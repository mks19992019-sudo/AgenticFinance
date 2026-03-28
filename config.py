import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# ── LLM (Ollama via OpenAI-compatible API) ─────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "https://ollama.com/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "minimax-m2:cloud")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")

# ── LangSmith Tracing ───────────────────────────────────────────────────────
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "money-mentor-backend").strip()
LANGSMITH_ENDPOINT = os.getenv(
    "LANGSMITH_ENDPOINT",
    "https://api.smith.langchain.com",
).strip()
LANGSMITH_TRACING = os.getenv(
    "LANGSMITH_TRACING",
    os.getenv("LANGCHAIN_TRACING_V2", "false"),
).strip().lower() in {"1", "true", "yes", "on"}

if LANGSMITH_API_KEY:
    os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGSMITH_ENDPOINT"] = LANGSMITH_ENDPOINT
    os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT
    os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT

    tracing_value = "true" if LANGSMITH_TRACING else "false"
    os.environ["LANGSMITH_TRACING"] = tracing_value
    os.environ["LANGCHAIN_TRACING_V2"] = tracing_value

# ── MCP Server ──────────────────────────────────────────────────────────────
MCP_SERVER_HOST = os.getenv("MCP_SERVER_HOST", "127.0.0.1")
MCP_SERVER_PORT = int(os.getenv("MCP_SERVER_PORT", "8001"))
MCP_SERVER_URL = f"http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}"
MCP_SERVER_STARTUP_TIMEOUT = float(os.getenv("MCP_SERVER_STARTUP_TIMEOUT", "10"))

# ── FastAPI ─────────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ── Persistence ─────────────────────────────────────────────────────────────
CHECKPOINT_DB_PATH = os.getenv(
    "CHECKPOINT_DB_PATH",
    str(BASE_DIR / "data" / "checkpoints.db"),
)

# ── Intent requirements ─────────────────────────────────────────────────────
INTENT_REQUIRED_FIELDS = {
    "fire_plan": ["age", "monthly_income", "monthly_expenses"],
    "tax": ["monthly_income"],
    "health_score": ["age", "monthly_income", "monthly_expenses", "existing_investments"],
    "mf_xray": ["existing_investments"],
    "life_event": ["monthly_income"],
}

MF_PRICE_KEYWORDS = {
    "price",
    "share price",
    "stock price",
    "nav",
    "market today",
    "market update",
    "trading at",
    "quote",
    "index",
    "nifty",
    "sensex",
    "news",
}
MF_PORTFOLIO_KEYWORDS = {
    "portfolio",
    "holdings",
    "review my",
    "xray",
    "overlap",
    "rebalance",
    "analyse my",
    "analyze my",
}
MF_RECOMMENDATION_KEYWORDS = {
    "which fund",
    "best fund",
    "best sip",
    "recommend",
    "recommendation",
    "where should i invest",
    "fund suggestion",
}


def get_required_fields(intent: str, latest_message: str = "") -> list[str]:
    text = (latest_message or "").strip().lower()

    if intent == "mf_xray":
        if any(keyword in text for keyword in MF_PRICE_KEYWORDS):
            return []
        if any(keyword in text for keyword in MF_PORTFOLIO_KEYWORDS):
            return ["existing_investments"]
        if any(keyword in text for keyword in MF_RECOMMENDATION_KEYWORDS):
            return ["risk_appetite", "financial_goals"]
        return []

    return list(INTENT_REQUIRED_FIELDS.get(intent, []))


# ── Natural language questions for each field ───────────────────────────────
FIELD_QUESTIONS = {
    "age": "How old are you right now?",
    "monthly_income": (
        "What is your approximate monthly income in hand? "
        "You can say something like '1.5 lakh per month' or '90k'."
    ),
    "monthly_expenses": (
        "Roughly how much do you spend in a month across rent, EMI, food, bills, and lifestyle?"
    ),
    "existing_investments": (
        "What investments do you already have, even roughly? "
        "Mutual funds, stocks, PPF, FD, EPF, NPS, anything is fine."
    ),
    "risk_appetite": (
        "Which risk style sounds most like you: conservative, moderate, or aggressive?"
    ),
    "financial_goals": (
        "What is the main goal you want this plan to support right now? "
        "For example retirement, buying a house, child education, or wealth creation."
    ),
    "existing_loans_emi": (
        "Do you have any active loans or EMIs? If yes, what is the total monthly EMI amount?"
    ),
}

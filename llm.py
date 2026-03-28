from __future__ import annotations

from langchain_openai import ChatOpenAI

from config import OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_MODEL

OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
MODEL_ALIASES = {
    "minimax-m2.7": "minimax-m2:cloud",
}


def _normalized_base_url() -> str:
    return (OLLAMA_BASE_URL or OLLAMA_CLOUD_BASE_URL).rstrip("/")


def _normalized_model() -> str:
    raw_model = (OLLAMA_MODEL or "").strip()
    return MODEL_ALIASES.get(raw_model, raw_model or "minimax-m2:cloud")


def get_llm(*, temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=OLLAMA_API_KEY,
        base_url=_normalized_base_url(),
        model=_normalized_model(),
        temperature=temperature,
        max_retries=2,
    )

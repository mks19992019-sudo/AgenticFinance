# testing done
import json
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from json_utils import message_text, parse_json_response
from llm import get_llm
from state import GraphState

llm = get_llm(temperature=0.0)


class IntentClassification(BaseModel):
    intent: Literal[
        "mf_xray",
        "fire_plan",
        "tax",
        "health_score",
        "life_event",
    ] = Field(description="The best matching routing intent for the user's message")
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level for the classification"
    )
    reason: str = Field(description="One short line explaining the classification")


intent_parser = PydanticOutputParser(pydantic_object=IntentClassification)


def _keyword_intent_fallback(message: str) -> str:
    text = (message or "").strip().lower()

    mf_xray_keywords = (
        "mutual fund",
        "sip",
        "nav",
        "stock",
        "share",
        "portfolio",
        "etf",
        "market",
        "nifty",
        "sensex",
    )
    fire_keywords = (
        "fire",
        "retire",
        "retirement",
        "corpus",
        "financial independence",
    )
    tax_keywords = (
        "tax",
        "80c",
        "hra",
        "deduction",
        "capital gains",
        "regime",
        "itr",
    )
    health_keywords = (
        "health score",
        "financial health",
        "money health",
        "scorecard",
        "review my finances",
    )
    life_event_keywords = (
        "bonus",
        "inheritance",
        "marriage",
        "wedding",
        "baby",
        "job change",
        "buying a house",
        "home loan",
    )

    if any(keyword in text for keyword in mf_xray_keywords):
        return "mf_xray"
    if any(keyword in text for keyword in fire_keywords):
        return "fire_plan"
    if any(keyword in text for keyword in tax_keywords):
        return "tax"
    if any(keyword in text for keyword in health_keywords):
        return "health_score"
    if any(keyword in text for keyword in life_event_keywords):
        return "life_event"
    return "health_score"


def _parse_intent_response(raw_text: str) -> IntentClassification | None:
    try:
        return intent_parser.parse(raw_text)
    except Exception:
        pass

    try:
        payload = parse_json_response(raw_text)
        if isinstance(payload, dict):
            return IntentClassification.model_validate(payload)
    except Exception:
        pass

    return None


def intent_classifier_node(state: GraphState) -> GraphState:
    messages = state.get("messages", [])
    last_msg = message_text(messages[-1]) if messages else ""
    format_instructions = intent_parser.get_format_instructions()

    prompt = f"""
You are a financial intent classification engine for an Indian personal finance assistant.
Your only job is to classify the user's message into one of these intents:

- mf_xray
- fire_plan
- tax
- health_score
- life_event

Routing rules:
- Prices, stocks, market movement, portfolio review, funds, SIPs, ETF questions -> mf_xray
- Retirement, FIRE, corpus, retirement SIP, early retirement -> fire_plan
- Tax, 80C, old vs new regime, HRA, capital gains, deductions -> tax
- Financial health check, scorecard, money health, overall financial review -> health_score
- Bonus, inheritance, marriage, baby, job change, buying a house -> life_event
- Beginner, broad, or unclear finance questions should default to health_score

{format_instructions}

User message: {json.dumps(last_msg)}
"""

    try:
        response = llm.invoke(prompt)
        result = _parse_intent_response(message_text(response))
        intent = result.intent if result is not None else _keyword_intent_fallback(last_msg)
    except Exception:
        intent = _keyword_intent_fallback(last_msg)

    state["active_intent"] = intent
    state["is_followup"] = False
    return state

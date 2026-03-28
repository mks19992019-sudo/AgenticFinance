from __future__ import annotations

from config import get_required_fields
from state import GraphState

SPECIALIST_INTENTS = {
    "fire_plan",
    "mf_xray",
    "tax",
    "health_score",
    "life_event",
}
DEFAULT_INTENT = "health_score"


def is_missing_value(field: str, value) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True

    if field == "existing_investments":
        if isinstance(value, dict):
            has_total = value.get("total_value") is not None
            has_breakdown = bool(value.get("breakdown"))
            return not has_total and not has_breakdown
        return not bool(value)

    return False


def _normalized_intent(intent: str | None) -> str:
    if intent in SPECIALIST_INTENTS:
        return intent
    return DEFAULT_INTENT


def data_guardian_node(state: GraphState) -> GraphState:
    intent = _normalized_intent(state.get("active_intent"))
    profile = state.get("user_profile", {})
    latest_message = ""
    if state.get("messages"):
        latest = state["messages"][-1]
        latest_message = (
            latest.get("content", "") if isinstance(latest, dict) else str(latest)
        )

    required = get_required_fields(intent, latest_message)

    missing = [
        field
        for field in required
        if is_missing_value(field, profile.get(field))
    ]

    state["active_intent"] = intent
    state["required_fields"] = required
    state["missing_fields"] = missing
    state["data_ready"] = len(missing) == 0
    return state


def data_guardian_router(state: GraphState) -> str:
    if state.get("missing_fields"):
        return "collection_agent"

    return _normalized_intent(state.get("active_intent"))

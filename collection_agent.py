#done testing
import json

from langgraph.types import interrupt

from config import FIELD_QUESTIONS
from json_utils import json_safe_messages, message_text, parse_json_response
from llm import get_llm
from state import GraphState

llm = get_llm(temperature=0.0)


def _normalize_collected_value(field: str, value):
    if value is None:
        return None

    if field == "risk_appetite" and isinstance(value, str):
        return value.strip().lower()

    if field == "existing_investments":
        if isinstance(value, (int, float)):
            return {"total_value": float(value), "breakdown": {}}
        if isinstance(value, dict):
            breakdown = value.get("breakdown", {})
            total_value = value.get("total_value")
            if total_value is None and isinstance(breakdown, dict):
                numeric_values = [
                    float(raw)
                    for raw in breakdown.values()
                    if isinstance(raw, (int, float))
                ]
                total_value = sum(numeric_values) if numeric_values else 0
            return {
                "total_value": float(total_value or 0),
                "breakdown": breakdown if isinstance(breakdown, dict) else {},
            }

    return value


def _fallback_question(field: str) -> str:
    return FIELD_QUESTIONS.get(field, f"Could you share your {field}?")


def _append_user_reply(messages: list, reply_text: str) -> list:
    cleaned_reply = (reply_text or "").strip()
    if not cleaned_reply:
        return list(messages)

    existing_messages = list(messages)
    if existing_messages:
        last_message = existing_messages[-1]
        if (
            isinstance(last_message, dict)
            and last_message.get("role") == "user"
            and str(last_message.get("content", "")).strip() == cleaned_reply
        ):
            return existing_messages

    return existing_messages + [{"role": "user", "content": cleaned_reply}]


async def _build_collection_question(
    field: str,
    state: GraphState,
) -> str:
    fallback_question = _fallback_question(field)
    recent_messages = json_safe_messages(list(state.get("messages", []))[-4:])
    profile = state.get("user_profile", {})
    intent = state.get("active_intent", "health_score") or "health_score"

    prompt = f"""
You are writing one warm follow-up question for a financial assistant.

ACTIVE INTENT:
{intent}

FIELD TO COLLECT:
{field}

KNOWN PROFILE:
{json.dumps(profile, indent=2)}

RECENT CONVERSATION:
{json.dumps(recent_messages, indent=2)}

DEFAULT QUESTION:
{json.dumps(fallback_question)}

PERSONALITY:
- You are friendly, calm, and conversational.
- You sound like a helpful human, not a form or chatbot.
- Keep the user comfortable and not overwhelmed.

RULES:
- Write only one short natural question.
- Ask only for the target field.
- Do not ask for multiple details at once.
- Keep it conversational and reassuring.
- Avoid repeating the exact same phrasing used earlier.
- If the user seems confused or hesitant, make the question softer.

STYLE:
- Use simple everyday language.
- Keep it under 15–20 words.
- Add examples only if helpful (especially for money).

EXAMPLES:
- "Roughly how much do you spend each month, including rent and food?"
- "About how much can you invest monthly — even a rough number works."

OUTPUT:
- Return plain text only (no JSON, no labels).
"""

    try:
        response = await llm.ainvoke(prompt)
        question = message_text(response).strip()
        return question or fallback_question
    except Exception:
        return fallback_question


async def _extract_collected_value(
    *,
    field: str,
    question: str,
    user_answer: str,
    state: GraphState,
):
    recent_messages = json_safe_messages(list(state.get("messages", []))[-4:])
    profile = state.get("user_profile", {})

    extract_prompt = f"""
Extract the best value for the field '{field}' from the user's latest reply.

QUESTION ASKED:
{json.dumps(question)}

USER'S LATEST REPLY:
{json.dumps(user_answer)}

KNOWN PROFILE:
{json.dumps(profile, indent=2)}

RECENT CONVERSATION:
{json.dumps(recent_messages, indent=2)}

Rules:
- Return only valid JSON with exactly one key: {json.dumps(field)}
- Use the latest reply as the primary source, but use the recent conversation when needed for context.
- If the reply is vague, infer only when the intent is clear and low-risk.
- If the answer still does not provide the field, return null for that field.
- Convert money values to rupees.
- Age must be an integer.
- monthly_income, monthly_expenses, existing_loans_emi must be monthly rupees.
- existing_investments must look like:
  {{"total_value": 500000, "breakdown": {{"mutual_funds": 300000, "fd": 200000}}}}
- If the user says they have none, use:
  {{"total_value": 0, "breakdown": {{}}}}
- risk_appetite must be one of conservative, moderate, aggressive.
"""

    response = await llm.ainvoke(extract_prompt)
    extracted = parse_json_response(message_text(response))
    return _normalize_collected_value(field, extracted.get(field))


async def collection_agent_node(state: GraphState) -> GraphState:
    missing = state.get("missing_fields", [])
    if not missing:
        return state

    next_field = missing[0]
    question = await _build_collection_question(next_field, state)

    user_answer = interrupt(
        {
            "question": question,
            "collecting_field": next_field,
            "fields_remaining": len(missing),
            "fields_done": len(state.get("required_fields", [])) - len(missing),
        }
    )

    profile = dict(state.get("user_profile", {}))
    user_answer_text = message_text(user_answer)
    state["messages"] = _append_user_reply(state.get("messages", []), user_answer_text)

    try:
        value = await _extract_collected_value(
            field=next_field,
            question=question,
            user_answer=user_answer_text,
            state=state,
        )
        if value is not None:
            profile[next_field] = value
    except Exception:
        pass

    state["user_profile"] = profile
    return state

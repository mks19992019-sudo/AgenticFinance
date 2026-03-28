import json

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from json_utils import json_safe_messages, message_text
from llm import get_llm
from state import GraphState

llm = get_llm(temperature=0.0)


class FollowupDecision(BaseModel):
    is_followup: bool = Field(
        description="true if the new user message continues the current active topic, otherwise false"
    )
    reason: str = Field(description="one short line explaining the routing choice")


followup_parser = PydanticOutputParser(pydantic_object=FollowupDecision)


def supervisor_node(state: GraphState) -> GraphState:
    messages = state.get("messages", [])
    active_intent = state.get("active_intent")

    if not active_intent or len(messages) <= 1:
        state["is_followup"] = False
        return state

    last_msg = message_text(messages[-1])
    recent_messages = json_safe_messages(messages[-4:])
    format_instructions = followup_parser.get_format_instructions()

    prompt = f"""
You are a conversation router for a financial assistant.

Current active topic: {active_intent}
Recent conversation (last 4 messages):
{json.dumps(recent_messages, indent=2)}

New user message: "{last_msg}"

Decide whether the new message is a follow-up to the active topic or a new topic.
{format_instructions}
"""

    try:
        response = llm.invoke(prompt)
        result = followup_parser.parse(message_text(response))
        state["is_followup"] = result.is_followup
    except Exception:
        state["is_followup"] = False

    return state


def supervisor_router(state: GraphState) -> str:
    if state.get("is_followup") and state.get("active_intent"):
        return "data_guardian"
    return "intent_classifier"

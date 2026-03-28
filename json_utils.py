from __future__ import annotations

import json
import re
from typing import Any


_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*|\s*```\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def message_text(message: Any) -> str:
    if isinstance(message, str):
        return message

    content = getattr(message, "content", None)

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts).strip()

    if content is not None:
        return str(content).strip()

    return str(message).strip()


def message_role(message: Any) -> str:
    if isinstance(message, dict):
        role = message.get("role") or message.get("type")
        return str(role or "user")

    role = getattr(message, "role", None)
    if role:
        return str(role)

    msg_type = getattr(message, "type", None)
    if msg_type == "human":
        return "user"
    if msg_type == "ai":
        return "assistant"
    if msg_type == "system":
        return "system"

    return "user"


def json_safe_message(message: Any) -> dict[str, str]:
    return {
        "role": message_role(message),
        "content": message_text(message),
    }


def json_safe_messages(messages: list[Any]) -> list[dict[str, str]]:
    return [json_safe_message(message) for message in messages]


def parse_json_response(raw_text: str) -> Any:
    cleaned = _CODE_FENCE_RE.sub("", raw_text or "").strip()
    if not cleaned:
        raise ValueError("LLM returned an empty response")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    first_object = cleaned.find("{")
    first_array = cleaned.find("[")
    starts = [index for index in (first_object, first_array) if index != -1]
    if not starts:
        raise ValueError(f"No JSON object found in response: {cleaned!r}")

    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    if end <= start:
        raise ValueError(f"Incomplete JSON object in response: {cleaned!r}")

    return json.loads(cleaned[start : end + 1])

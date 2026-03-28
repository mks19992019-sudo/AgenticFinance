from __future__ import annotations

import json
from typing import Iterable

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

from config import MCP_SERVER_URL
from json_utils import message_text


def finance_mcp_config() -> dict:
    return {
        "finance_tools": {
            "url": f"{MCP_SERVER_URL}/sse",
            "transport": "sse",
        }
    }


def select_tools(tools, names: Iterable[str]):
    wanted = set(names)
    selected = [tool for tool in tools if getattr(tool, "name", None) in wanted]
    return selected or tools


async def load_finance_tools(names: Iterable[str]):
    client = MultiServerMCPClient(finance_mcp_config())
    tools = await client.get_tools()
    return select_tools(tools, names)


async def run_finance_agent(
    *,
    llm,
    system: str,
    messages: list[dict],
    tool_names: Iterable[str],
    empty_response_fallback: str,
) -> str:
    try:
        tools = await load_finance_tools(tool_names)
        agent = create_react_agent(llm, tools)
        result = await agent.ainvoke(
            {
                "messages": [
                    {"role": "system", "content": system},
                    *messages,
                ]
            }
        )
        final_text = extract_final_text(result)
        if final_text:
            return final_text
    except Exception:
        pass

    try:
        response = await llm.ainvoke(
            [
                {"role": "system", "content": system},
                *messages,
            ]
        )
        fallback_text = message_text(response).strip()
        if fallback_text:
            return fallback_text
    except Exception:
        pass

    return empty_response_fallback


def profile_json(profile: dict) -> str:
    return json.dumps(profile or {}, indent=2, ensure_ascii=False)


def extract_final_text(result: dict) -> str:
    messages = result.get("messages", [])
    if not messages:
        return ""
    return message_text(messages[-1]).strip()


def append_agent_response(state: dict, response: str) -> dict:
    state["messages"] = list(state.get("messages", [])) + [
        {"role": "assistant", "content": response}
    ]
    state["agent_response"] = response
    return state

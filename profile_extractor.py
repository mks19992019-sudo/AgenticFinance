from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, Field

from json_utils import message_text, parse_json_response
from llm import get_llm
from state import GraphState, empty_user_profile

llm = get_llm(temperature=0.0)


class ProfileUpdate(BaseModel):
    age: Optional[int] = None
    monthly_income: Optional[float] = Field(None, description="Monthly income in rupees")
    monthly_expenses: Optional[float] = Field(None, description="Monthly expenses in rupees")
    risk_appetite: Optional[str] = None
    financial_goals: Optional[str] = None
    existing_investments: Optional[dict[str, Any]] = None
    existing_loans_emi: Optional[float] = Field(None, description="Monthly EMI in rupees")
    has_term_insurance: Optional[bool] = None
    has_health_insurance: Optional[bool] = None
    emergency_fund_months: Optional[float] = None
    tax_regime: Optional[str] = None
    employer: Optional[str] = None
    city: Optional[str] = None


def _normalize_profile_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)

    risk = normalized.get("risk_appetite")
    if isinstance(risk, str):
        normalized["risk_appetite"] = risk.strip().lower()

    regime = normalized.get("tax_regime")
    if isinstance(regime, str):
        normalized["tax_regime"] = regime.strip().lower()

    goals = normalized.get("financial_goals")
    if isinstance(goals, list):
        cleaned_goals: list[str] = []
        for goal in goals:
            if isinstance(goal, str) and goal.strip():
                cleaned_goals.append(goal.strip())
            elif isinstance(goal, dict):
                goal_text = goal.get("type") or goal.get("goal") or goal.get("name")
                if goal_text:
                    cleaned_goals.append(str(goal_text).strip())
        normalized["financial_goals"] = ", ".join(cleaned_goals) if cleaned_goals else None

    investments = normalized.get("existing_investments")
    if isinstance(investments, (int, float)):
        normalized["existing_investments"] = {
            "total_value": float(investments),
            "breakdown": {},
        }
    elif isinstance(investments, dict):
        breakdown = investments.get("breakdown")
        total_value = investments.get("total_value")

        if breakdown is None and all(isinstance(value, (int, float)) for value in investments.values()):
            breakdown = {
                str(key): float(value)
                for key, value in investments.items()
            }

        if isinstance(breakdown, dict):
            breakdown = {
                str(key): float(value)
                for key, value in breakdown.items()
                if isinstance(value, (int, float))
            }
        else:
            breakdown = {}

        if total_value is None and breakdown:
            total_value = sum(breakdown.values())
        elif isinstance(total_value, (int, float)):
            total_value = float(total_value)

        normalized["existing_investments"] = {
            "total_value": total_value if total_value is not None else 0,
            "breakdown": breakdown,
        }

    return normalized




# main agent

async def profile_extractor_node(state: GraphState) -> GraphState:
    messages = state.get("messages", [])
    #error handling
    if not messages:
        state["user_profile"] = {
            **empty_user_profile(),
            **(state.get("user_profile") or {}),
        }
        return state
    # fall back error handling
    last_message = messages[-1]
    if isinstance(last_message, dict) and last_message.get("role") != "user":
        return state

    last_user_message = message_text(last_message)
    current_profile = {
        **empty_user_profile(),
        **(state.get("user_profile") or {}),
    }


    prompt = f"""
You extract structured finance profile updates from the user's latest message.

CURRENT PROFILE:
{json.dumps(current_profile, indent=2)}

USER MESSAGE:
{json.dumps(last_user_message)}

Return ONLY a valid JSON object with fields that were newly shared or corrected.

Allowed fields:
- age
- monthly_income
- monthly_expenses
- risk_appetite
- financial_goals
- existing_investments
- existing_loans_emi
- has_term_insurance
- has_health_insurance
- emergency_fund_months
- tax_regime
- employer
- city

Rules:
- Do not return null values.
- Do not return keys that were not mentioned.
- Convert all money values to rupees.
- monthly_income must always be monthly rupees.
- monthly_expenses must always be monthly rupees.
- existing_loans_emi must always be monthly rupees.
- Convert yearly income into monthly_income.
  Example: "18 lakh per year" -> 150000
- Convert shorthand values.
  Example: "1.5 lakh" -> 150000, "60k" -> 60000, "1 cr" -> 10000000
- existing_investments must be an object like:
  {{"total_value": 500000, "breakdown": {{"mutual_funds": 300000, "fd": 200000}}}}
- If the user says they have no investments, use:
  {{"total_value": 0, "breakdown": {{}}}}
- risk_appetite must be one of: conservative, moderate, aggressive
- financial_goals should be a short phrase, not a paragraph.
- If the user mentions insurance, extract booleans where clear.

Example output:
{{"age": 29, "monthly_income": 150000, "financial_goals": "retire by 45"}}
"""

    try:
        response = await llm.ainvoke(prompt)
        payload = parse_json_response(message_text(response))
        if not isinstance(payload, dict):
            raise ValueError("Profile extractor returned a non-object payload")

        profile_update = ProfileUpdate.model_validate(
            _normalize_profile_payload(payload)
        ).model_dump(exclude_none=True)

        for key, value in profile_update.items():
            if value not in ("", {}, []):
                current_profile[key] = value
    except Exception:
        pass

    state["user_profile"] = current_profile
    return state

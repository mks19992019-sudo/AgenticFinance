from __future__ import annotations

from typing import Any, Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


class UserProfile(TypedDict, total=False):
    age: Optional[int]
    monthly_income: Optional[float]
    monthly_expenses: Optional[float]
    risk_appetite: Optional[str]
    financial_goals: Optional[str]
    existing_investments: Optional[dict[str, Any]]
    existing_loans_emi: Optional[float]
    has_term_insurance: Optional[bool]
    has_health_insurance: Optional[bool]
    emergency_fund_months: Optional[float]
    tax_regime: Optional[str]
    employer: Optional[str]
    city: Optional[str]


class GraphState(TypedDict):
    messages: Annotated[list[dict[str, Any]], add_messages]
    active_intent: Optional[str]
    is_followup: bool
    user_profile: UserProfile
    required_fields: list[str]
    missing_fields: list[str]
    data_ready: bool
    agent_response: Optional[str]


def empty_user_profile() -> UserProfile:
    return {
        "age": None,
        "monthly_income": None,
        "monthly_expenses": None,
        "risk_appetite": None,
        "financial_goals": None,
        "existing_investments": {},
        "existing_loans_emi": None,
        "has_term_insurance": None,
        "has_health_insurance": None,
        "emergency_fund_months": None,
        "tax_regime": None,
        "employer": None,
        "city": None,
    }

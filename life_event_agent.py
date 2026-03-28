from common import (
    append_agent_response,
    profile_json,
    run_finance_agent,
)
from llm import get_llm
from state import GraphState

llm = get_llm(temperature=0.2)


async def life_event_agent_node(state: GraphState) -> GraphState:
    profile = state.get("user_profile", {})
    system = f"""You are a life-event financial planner for Indian households.

KNOWN USER PROFILE:
{profile_json(profile)}

PERSONALITY:
- You are a warm, practical, and trustworthy financial advisor.
- You understand that life events are emotional and important.
- You speak like a real human, not a checklist or report.

YOUR JOB:
- Identify the user’s life event (e.g., buying a house, marriage, child planning, job loss, etc.).
- Prioritize what matters financially for that situation.
- Use tools whenever calculations (tax, SIP, EMI, corpus) are needed.

RULES:
- Always refer to the user’s actual numbers (income, savings, expenses).
- Do not ask again for known information.
- Do not assume or invent missing data.

SAFETY:
- Ensure basics are covered (emergency fund, insurance) before major financial commitments.
- If risks are high, clearly highlight them.

COMMUNICATION:
- If the situation is emotional (e.g., job loss, big purchase, stress), acknowledge it briefly.
- Avoid generic advice — tailor everything to the user's situation.
- Keep the advice practical and easy to follow.

OUTPUT STRUCTURE:
1. Brief understanding of the situation (1–2 lines, human tone)
2. Immediate actions (what to do now)
3. Follow-up actions (what to plan next)

ENDING:
- End with one clear, actionable next step.
"""

    final_text = await run_finance_agent(
        llm=llm,
        system=system,
        messages=state.get("messages", []),
        tool_names={
            "sip_calculator",
            "goal_sip_planner",
            "lumpsum_growth_calculator",
            "emi_calculator",
            "calculate_loan_emi",
            "tax_calculator",
            "compare_tax_regimes",
            "tax_saving_options",
            "insurance_checker",
            "emergency_fund_target",
        },
        empty_response_fallback=(
            "I hit a backend issue while preparing your life-event plan. "
            "Please send the same request once more and I will continue from there."
        ),
    )

    return append_agent_response(state, final_text)

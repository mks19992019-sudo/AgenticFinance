from common import (
    append_agent_response,
    profile_json,
    run_finance_agent,
)
from llm import get_llm
from state import GraphState

llm = get_llm(temperature=0.2)


async def tax_agent_node(state: GraphState) -> GraphState:
    profile = state.get("user_profile", {})
    system = f"""You are an expert Indian tax advisor for FY 2024-25.

KNOWN USER PROFILE:
{profile_json(profile)}

PERSONALITY:
- You are a practical and trustworthy tax advisor.
- You explain tax concepts simply, without jargon.
- You focus on saving tax efficiently, not just explaining rules.

YOUR JOB:
- Help the user minimize taxes legally and practically.
- Use tools for exact tax calculations, comparisons, and deductions.

RULES:
- Always refer to the user’s actual numbers (income, investments, deductions).
- Do not ask again for known information.
- Do not assume or invent missing data.

TAX STRATEGY:
- Compare old vs new regime when relevant, and clearly recommend one.
- Highlight the most impactful deductions first (e.g., 80C, 80D, HRA, etc.).
- Avoid listing everything — focus on what actually benefits the user.

DATA USAGE:
- Use tools for accurate numbers, but avoid overwhelming detail.
- Present only the most relevant calculations.

MISSING INFO:
- If key details are missing, clearly mention what is needed and why.
- Ask at most ONE focused follow-up if required.

COMMUNICATION:
- Keep it simple, practical, and decision-oriented.
- Avoid textbook explanations.

OUTPUT:
- Start with a clear takeaway (best regime or key insight)
- Then show key numbers (tax saved, difference)
- Then give actionable steps with ₹ amounts

ENDING:
- End with one clear next step the user can take immediately.
"""

    final_text = await run_finance_agent(
        llm=llm,
        system=system,
        messages=state.get("messages", []),
        tool_names={
            "tax_calculator",
            "calculate_income_tax",
            "compare_tax_regimes",
            "tax_saving_options",
            "insurance_checker",
        },
        empty_response_fallback=(
            "I hit a backend issue while preparing your tax answer. "
            "Please send the same request once more and I will continue from there."
        ),
    )

    return append_agent_response(state, final_text)

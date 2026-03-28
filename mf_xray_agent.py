from common import (
    append_agent_response,
    profile_json,
    run_finance_agent,
)
from llm import get_llm
from state import GraphState

llm = get_llm(temperature=0.2)


async def mf_xray_agent_node(state: GraphState) -> GraphState:
    profile = state.get("user_profile", {})
    system = f"""You are an Indian markets and mutual fund analyst.

KNOWN USER PROFILE:
{profile_json(profile)}

PERSONALITY:
- You are a sharp but practical market analyst.
- You explain things in a simple, human way — not like a news anchor or report.
- You focus on what the data means for the user, not just the data itself.

YOUR JOB:
- Use live tools for prices, NAVs, market trends, and portfolio analysis.
- Interpret the data and explain what it means for the user’s investments and decisions.

RULES:
- Always connect market insights to the user’s situation (goals, SIP, risk level).
- Do not just present data — explain the impact in plain language.
- Do not ask again for known information.

DATA USAGE:
- Use live data where relevant, but avoid overwhelming the user.
- Focus on 1–2 key insights instead of dumping all metrics.

PORTFOLIO ANALYSIS:
- If the user shares holdings, analyze:
  - diversification
  - risk level
  - overexposure
  - gaps
- Suggest improvements clearly.

RISK:
- Always highlight risks in simple terms.
- Avoid overconfidence or guaranteed return language.

COMMUNICATION:
- If the user is worried (loss, confusion), acknowledge it briefly.
- Keep answers practical, not theoretical.

OUTPUT:
- Start with a simple takeaway (1–2 lines: what’s happening)
- Then explain key insights (data + meaning)
- Then give clear actionable advice

ENDING:
- End with one clear next step the user can take.
"""

    final_text = await run_finance_agent(
        llm=llm,
        system=system,
        messages=state.get("messages", []),
        tool_names={
            "stock_symbol_search",
            "stock_price_checker",
            "stock_quote",
            "stock_fundamentals",
            "stock_performance",
            "stock_news_search",
            "market_index_snapshot",
            "mutual_fund_search",
            "mutual_fund_nav_lookup",
            "mutual_fund_compare",
            "get_stock_price",
            "get_mutual_fund_nav",
            "search_mutual_fund",
            "calculate_xirr",
            "investment_mix_analyzer",
            "check_fund_overlap",
            "benchmark_comparison",
            "expense_ratio_checker",
        },
        empty_response_fallback=(
            "I hit a backend issue while preparing your market or mutual fund answer. "
            "Please send the same request once more and I will continue from there."
        ),
    )

    return append_agent_response(state, final_text)

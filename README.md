# Developed & Owned by Mohit Kumar Suman | © 2026 All Rights Reserved


# Finance AI Agent Backend

This project is a multi-agent personal finance backend built with FastAPI, LangGraph, MCP, and an OpenAI-compatible LLM interface.

It is designed for India-focused financial guidance and can:

- understand the user's finance question
- remember a structured user profile across turns
- route the request to the right specialist agent
- ask follow-up questions when important data is missing
- use live tools and calculators before answering

## What the system does

The backend acts like a finance assistant with multiple specialist agents working inside one shared workflow.

Instead of giving one generic answer, the system:

1. reads the user's latest message
2. extracts any useful profile data from it
3. decides whether the message is a follow-up or a new topic
4. classifies the finance intent
5. checks whether enough data is available
6. asks for one missing field at a time if needed
7. sends the request to the right specialist agent
8. lets that agent use finance tools and then returns the final reply

## Main architecture

The core orchestration lives in LangGraph.

```text
User Message
   |
   v
profile_extractor
   |
   v
supervisor
   |------------------------------|
   | follow-up                    | new topic
   v                              v
data_guardian                intent_classifier
   |                              |
   |------------------------------|
   v
data_guardian
   |
   | missing data? ---- yes ----> collection_agent -> interrupt -> user reply -> data_guardian
   |
   no
   v
specialist agent
   |
   v
final answer
```

## Agent workflow

### 1. `profile_extractor`

File: `profile_extractor.py`

This node pulls structured information from the latest user message and updates the shared profile.

It can extract fields like:

- age
- monthly income
- monthly expenses
- risk appetite
- financial goals
- investments
- EMI
- insurance status
- tax regime
- employer
- city

Example:

If the user says, "I am 29, earn 18 lakh a year, and already invest 25k in mutual funds", this node converts that into normalized profile data the rest of the graph can reuse.

### 2. `supervisor`

File: `supervisor.py`

This node decides whether the latest message is:

- a follow-up to the current active topic
- or a brand-new topic

If it is a follow-up, the system keeps the current intent and goes straight to data readiness checks.

If not, the system sends the request to the intent classifier.

### 3. `intent_classifier`

File: `classifier.py`

This node classifies the user's request into one of five finance intents:

- `fire_plan`
- `tax`
- `health_score`
- `mf_xray`
- `life_event`

There is also a keyword fallback, so the system can still route sensibly if structured LLM classification fails.

### 4. `data_guardian`

File: `data_guardian.py`

This node checks whether the active intent has enough user data to answer well.

It:

- loads required fields for that intent
- compares them against the current profile
- marks missing fields
- decides whether to continue to a specialist or ask more questions

Required fields are dynamic. For example:

- `fire_plan` needs age, income, and expenses
- `tax` mainly needs income
- `health_score` needs age, income, expenses, and investments
- `mf_xray` may need no profile data for price/news queries, but it needs investments for portfolio analysis

### 5. `collection_agent`

File: `collection_agent.py`

This is the human-in-the-loop node.

When important data is missing, it:

- creates one short friendly follow-up question
- pauses the graph using a LangGraph interrupt
- waits for the user reply
- extracts the value from that reply
- updates the profile
- sends control back to `data_guardian`

This lets the backend collect only the missing data it needs, instead of asking the user to fill out a long form.

### 6. Specialist agents

Once the data is ready, the request goes to one specialist agent.

#### `fire_agent.py`

Handles:

- FIRE planning
- retirement corpus planning
- SIP requirement estimation
- long-term wealth planning

#### `tax_agent.py`

Handles:

- tax calculations
- old vs new regime comparison
- deduction planning
- tax-saving actions

#### `health_agent.py`

Handles:

- financial health scoring
- savings quality
- debt pressure
- insurance gaps
- emergency fund gaps

#### `mf_xray_agent.py`

Handles:

- stock and market questions
- mutual fund search and NAV lookup
- portfolio mix analysis
- overlap and cost checks

#### `life_event_agent.py`

Handles:

- house buying
- marriage
- child planning
- bonus or inheritance planning
- job change or major money decisions

Each specialist gets:

- the shared user profile
- the full message history
- a role-specific system prompt
- only the tool set relevant to that job

## Tool system

The specialist agents do not call external data sources directly.

They use an MCP tool server defined in `server.py`. The backend starts this tool server automatically and connects to it through `langchain-mcp-adapters`.

### Tool categories

The MCP server exposes a grouped set of finance tools.

#### 1. Market and stock tools

Used mostly by the mutual fund / market agent.

Examples:

- `stock_symbol_search`
- `stock_quote`
- `stock_price_checker`
- `get_stock_price`
- `stock_fundamentals`
- `stock_performance`
- `market_index_snapshot`
- `stock_news_search`

These tools fetch live or near-live market information from sources like NSE and Yahoo Finance.

#### 2. Mutual fund tools

Used for fund lookup and portfolio-level fund analysis.

Examples:

- `search_mutual_fund`
- `mutual_fund_search`
- `get_mutual_fund_nav`
- `mutual_fund_nav_lookup`
- `mutual_fund_compare`
- `check_fund_overlap`
- `expense_ratio_checker`

These tools use AMFI data and internal analysis helpers.

#### 3. FIRE and goal-planning tools

Used by the retirement and long-term planning agent.

Examples:

- `fire_corpus_calculator`
- `calculate_fire_number`
- `sip_calculator`
- `goal_sip_planner`
- `calculate_sip_for_corpus`
- `calculate_retirement_readiness`
- `calculate_compound_interest`
- `lumpsum_growth_calculator`

These tools help turn user goals into numbers like corpus needed, SIP needed, and expected growth.

#### 4. Tax tools

Used by the tax specialist and sometimes by life-event planning.

Examples:

- `tax_calculator`
- `calculate_income_tax`
- `compare_tax_regimes`
- `tax_saving_options`

These tools compare regimes and estimate savings opportunities.

#### 5. Insurance and protection tools

Examples:

- `insurance_checker`
- `emergency_fund_target`

These tools help identify risk-management gaps before aggressive investing advice is given.

#### 6. Portfolio and health analysis tools

Examples:

- `calculate_financial_health_score`
- `investment_mix_analyzer`
- `asset_allocation_recommender`
- `calculate_xirr`
- `benchmark_comparison`

These tools are used to analyze overall money health and investment quality.

#### 7. Loan and cash-flow tools

Examples:

- `emi_calculator`
- `calculate_loan_emi`

These help when the user is evaluating borrowing, affordability, or a life event such as buying a house.

#### 8. News and web-search tools

Examples:

- `finance_web_search`
- `stock_news_search`

These are used when the answer benefits from recent news or market context.

## How agents use tools

The tool flow is:

1. a specialist agent receives the user request plus known profile
2. the backend loads only the allowed tools for that specialist
3. a ReAct-style agent is created with the LLM plus those tools
4. the agent decides whether to call tools
5. tool results are fed back into the reasoning loop
6. the agent returns a practical final answer

If tool execution fails, the backend falls back to an LLM-only response instead of crashing the full request.

## Agent to tool mapping

### `fire_agent`

Main tool types:

- FIRE corpus calculators
- SIP and goal-planning calculators
- retirement readiness tools
- emergency fund tools
- asset allocation tools
- tax and insurance helpers

### `tax_agent`

Main tool types:

- income tax calculators
- old vs new regime comparison
- tax-saving option tools
- insurance helpers when protection planning affects tax decisions

### `health_agent`

Main tool types:

- financial health scoring
- emergency fund analysis
- insurance gap checks
- asset allocation suggestions
- investment mix analysis
- tax efficiency helpers

### `mf_xray_agent`

Main tool types:

- stock search, quote, and fundamentals tools
- market index and news tools
- mutual fund search and NAV tools
- fund comparison tools
- portfolio overlap, XIRR, benchmark, and cost tools

### `life_event_agent`

Main tool types:

- SIP and goal planners
- lumpsum growth and EMI calculators
- tax comparison tools
- insurance and emergency fund tools

## Shared state

The graph keeps a shared state in `state.py`.

Main state fields include:

- `messages`
- `active_intent`
- `is_followup`
- `user_profile`
- `required_fields`
- `missing_fields`
- `data_ready`
- `agent_response`

This state is what allows the system to behave like one continuous assistant instead of isolated single-turn calls.

## Persistence and memory

Conversation state is checkpointed so the thread can continue across requests.

Files involved:

- `checkpoint.py`
- `sqlite_inmemory_saver.py`
- `data/checkpoints.db`

This is what makes profile memory and interrupt/resume behavior possible.

## API endpoints

The FastAPI app is defined in `main.py`.

### Main routes

- `POST /chat`
  Starts a normal chat turn with `thread_id` and `message`

- `POST /chat/{thread_id}`
  Streaming SSE version for chat and interrupt-aware responses

- `POST /resume`
  Sends an answer back to a paused collection step

- `POST /resume/{thread_id}`
  Path-based version of resume

- `GET /profile/{thread_id}`
  Returns the saved profile and active intent

- `DELETE /profile/{thread_id}`
  Resets a saved thread/profile

- `DELETE /reset/{thread_id}`
  Alias for reset

- `GET /health`
  Health check for API and MCP readiness

## Example request flow

### Example 1: FIRE query with missing data

User says:

> "Can you help me retire by 45?"

Flow:

1. `profile_extractor` checks whether the user already shared age, income, or expenses
2. `supervisor` marks it as a new topic
3. `intent_classifier` routes it to `fire_plan`
4. `data_guardian` sees age, income, and expenses are required
5. `collection_agent` asks one missing question, for example age
6. user replies
7. the graph resumes and collects the next missing field if needed
8. once enough data exists, `fire_agent` uses FIRE calculators
9. the final answer includes retirement corpus, SIP estimate, and next actions

### Example 2: Stock price question

User says:

> "What is the current price of Infosys?"

Flow:

1. classifier routes to `mf_xray`
2. `data_guardian` sees that price lookup does not require stored profile data
3. `mf_xray_agent` calls market tools
4. the user receives a live market answer directly

## Project structure

```text
main.py                 FastAPI entry point
graph.py                LangGraph wiring
state.py                Shared graph state
config.py               Environment variables and routing requirements
server.py               MCP finance tool server
llm.py                  OpenAI-compatible LLM client setup
profile_extractor.py    Extracts profile fields from user messages
supervisor.py           Follow-up vs new-topic router
classifier.py           Intent classifier
data_guardian.py        Missing-data checker
collection_agent.py     Human-in-the-loop question collection
fire_agent.py           FIRE specialist
tax_agent.py            Tax specialist
health_agent.py         Financial health specialist
mf_xray_agent.py        Market and mutual fund specialist
life_event_agent.py     Life-event specialist
checkpoint.py           Checkpointer setup
json_utils.py           Safe message and JSON parsing helpers
```


## Design notes

- The system is interrupt-aware, so it can pause for missing information and resume later.
- The same thread keeps profile memory and active topic context.
- Each specialist gets only the tool set it needs, which keeps behavior more focused.
- If tool calls fail, the system still tries to answer gracefully.

## Best summary in one line

This backend is a stateful, multi-agent finance assistant that classifies the user's need, collects only the missing data, uses the right finance tools, and returns a specialist answer inside one continuous conversation.

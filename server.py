from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from html import unescape
from typing import Any

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from config import MCP_SERVER_HOST, MCP_SERVER_PORT

load_dotenv()

mcp = FastMCP("finance_tools", host=MCP_SERVER_HOST, port=MCP_SERVER_PORT)

REQUEST_TIMEOUT = 15
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
NSE_BASE_URL = "https://www.nseindia.com"
AMFI_NAV_URL = "https://www.amfiindia.com/spages/NAVAll.txt"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
AMFI_CACHE_TTL_SECONDS = 6 * 60 * 60
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"

_nse_session = requests.Session()
_nse_session.headers.update(
    {
        "User-Agent": USER_AGENT,
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": f"{NSE_BASE_URL}/",
    }
)
_amfi_cache: dict[str, Any] = {"fetched_at": 0.0, "rows": []}


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).replace(",", "").replace("%", "").strip()
    if not cleaned or cleaned in {"-", "--", "NA", "N/A", "None"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _normalize_nse_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if cleaned.endswith(".NS"):
        cleaned = cleaned[:-3]
    return cleaned


def _normalize_yahoo_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if "." in cleaned:
        return cleaned
    return f"{cleaned}.NS"


def _clean_text(value: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(unescape(no_tags).split())


def _bootstrap_nse_session() -> None:
    _nse_session.get(NSE_BASE_URL, timeout=REQUEST_TIMEOUT)


def _nse_get_json(path: str, params: dict[str, Any]) -> dict[str, Any]:
    last_response = None
    for _ in range(2):
        _bootstrap_nse_session()
        response = _nse_session.get(
            f"{NSE_BASE_URL}/{path.lstrip('/')}",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        last_response = response
        if response.status_code in {401, 403}:
            time.sleep(0.2)
            continue
        response.raise_for_status()
        return response.json()

    if last_response is not None:
        last_response.raise_for_status()
    raise RuntimeError("Unable to fetch data from NSE")


def _search_nse_symbols(query: str, limit: int = 5) -> list[dict[str, Any]]:
    data = _nse_get_json("api/search/autocomplete", {"q": query.strip()})
    matches = []

    for item in data.get("symbols", []):
        if item.get("result_type") != "symbol":
            continue
        if item.get("result_sub_type") != "equity":
            continue
        matches.append(
            {
                "symbol": item.get("symbol"),
                "company_name": item.get("symbol_info"),
                "series": item.get("activeSeries", []),
                "listing_date": item.get("listing_date"),
                "match_inputs": [
                    entry.get("input")
                    for entry in item.get("symbol_suggest", [])
                    if entry.get("input")
                ],
            }
        )
        if len(matches) >= limit:
            break

    return matches


def _resolve_stock_symbol(query: str) -> tuple[str, dict[str, Any] | None]:
    original = query.strip()
    direct_symbol = _normalize_nse_symbol(query)
    is_symbol_like = bool(re.fullmatch(r"[A-Z0-9&_-]{1,20}", direct_symbol))
    looks_like_explicit_ticker = original == original.upper() and " " not in original

    if is_symbol_like and looks_like_explicit_ticker:
        try:
            _nse_get_json("api/quote-equity", {"symbol": direct_symbol})
            return direct_symbol, None
        except Exception:
            pass

    matches = _search_nse_symbols(query, limit=1)
    if matches:
        return matches[0]["symbol"], matches[0]

    if is_symbol_like and looks_like_explicit_ticker:
        return direct_symbol, None

    raise ValueError(f"Could not resolve an NSE stock symbol for '{query}'")


def _google_news_search(query: str, limit: int = 5, days: int = 14) -> dict[str, Any]:
    q = query.strip()
    if days > 0:
        q = f"{q} when:{days}d"

    response = requests.get(
        GOOGLE_NEWS_RSS_URL,
        params={"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    channel = root.find("channel")
    if channel is None:
        return {"provider": "google_news_rss", "results": []}

    results = []
    for item in channel.findall("item")[:limit]:
        results.append(
            {
                "title": _clean_text(item.findtext("title", "")),
                "link": item.findtext("link", ""),
                "published_at": item.findtext("pubDate", ""),
                "source": item.findtext("source", ""),
            }
        )

    return {"provider": "google_news_rss", "results": results}


def _yahoo_chart(symbol: str, period: str = "6mo") -> dict[str, Any]:
    interval_map = {
        "1mo": "1d",
        "3mo": "1d",
        "6mo": "1d",
        "1y": "1wk",
        "5y": "1mo",
    }
    normalized_period = period if period in interval_map else "6mo"
    response = requests.get(
        YAHOO_CHART_URL.format(symbol=_normalize_yahoo_symbol(symbol)),
        params={"range": normalized_period, "interval": interval_map[normalized_period]},
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    data = response.json()
    result = (data.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise ValueError("No price history found")
    return result


def _parse_amfi_rows(raw_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    current_category = ""
    current_amc = ""

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("Scheme Code;"):
            continue

        parts = [part.strip() for part in line.split(";")]
        if len(parts) >= 6 and parts[0].isdigit():
            nav = _as_float(parts[4])
            rows.append(
                {
                    "scheme_code": parts[0],
                    "scheme_name": parts[3],
                    "nav": nav,
                    "date": parts[5],
                    "amc": current_amc,
                    "category": current_category,
                }
            )
            continue

        if "schemes" in line.lower():
            current_category = line
            continue

        current_amc = line

    return rows


def _load_amfi_rows(force_refresh: bool = False) -> list[dict[str, Any]]:
    now = time.time()
    if (
        not force_refresh
        and _amfi_cache["rows"]
        and now - _amfi_cache["fetched_at"] < AMFI_CACHE_TTL_SECONDS
    ):
        return _amfi_cache["rows"]

    response = requests.get(
        AMFI_NAV_URL,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    rows = _parse_amfi_rows(response.text)
    _amfi_cache["rows"] = rows
    _amfi_cache["fetched_at"] = now
    return rows


def _scheme_matches_filters(
    scheme_name: str,
    direct_only: bool,
    growth_only: bool,
) -> bool:
    name = scheme_name.lower()
    if direct_only and "direct" not in name:
        return False
    if growth_only and any(token in name for token in ("idcw", "dividend", "payout", "reinvestment")):
        return False
    return True


def _scheme_match_score(query: str, scheme_name: str) -> int:
    normalized_query = _normalize_text(query)
    normalized_name = _normalize_text(scheme_name)
    if not normalized_query:
        return 0
    if normalized_query == normalized_name:
        return 1000

    score = 0
    if normalized_query in normalized_name:
        score += 500

    name_tokens = set(normalized_name.split())
    query_tokens = normalized_query.split()
    score += sum(40 for token in query_tokens if token in name_tokens)

    if "direct" in query_tokens and "direct" in name_tokens:
        score += 20
    if "growth" in query_tokens and "growth" in name_tokens:
        score += 10
    if "regular" in query_tokens and "regular" in name_tokens:
        score += 10

    return score


def _find_scheme_matches(
    query: str,
    limit: int = 5,
    direct_only: bool = True,
    growth_only: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    rows = _load_amfi_rows()
    filtered = [
        row
        for row in rows
        if _scheme_matches_filters(row["scheme_name"], direct_only, growth_only)
    ]

    scored = [
        {**row, "_score": _scheme_match_score(query, row["scheme_name"])}
        for row in filtered
    ]
    matches = [row for row in scored if row["_score"] > 0]

    if not matches and (direct_only or growth_only):
        relaxed_matches, _ = _find_scheme_matches(
            query,
            limit=limit,
            direct_only=False,
            growth_only=False,
        )
        return relaxed_matches, True

    matches.sort(key=lambda row: (-row["_score"], row["scheme_name"]))
    cleaned = [{key: value for key, value in row.items() if key != "_score"} for row in matches[:limit]]
    return cleaned, False


def _asset_class_for_holding(name: str) -> str:
    normalized = _normalize_text(name)

    gold_keywords = {"gold", "sgb"}
    debt_keywords = {
        "ppf",
        "epf",
        "gpf",
        "pf",
        "fd",
        "rd",
        "debt",
        "liquid",
        "ultra",
        "gilt",
        "bond",
        "arb",
        "arbitrage",
        "money",
        "overnight",
    }
    cash_keywords = {"cash", "saving", "savings", "bank"}

    if any(token in normalized for token in gold_keywords):
        return "gold"
    if any(token in normalized for token in debt_keywords):
        return "debt"
    if any(token in normalized for token in cash_keywords):
        return "cash"
    return "equity"


def _flatten_investments(investments: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(investments, dict):
        return {}

    if "breakdown" in investments and isinstance(investments.get("breakdown"), dict):
        return {
            str(name): float(value)
            for name, value in investments["breakdown"].items()
            if isinstance(value, (int, float))
        }

    return {
        str(name): float(value)
        for name, value in investments.items()
        if isinstance(value, (int, float))
    }


@mcp.tool()
def get_stock_price(symbol: str) -> dict:
    quote = stock_quote(symbol)
    if quote.get("error"):
        return quote
    return {
        "symbol": quote.get("symbol"),
        "current_price": quote.get("last_price"),
        "previous_close": quote.get("previous_close"),
        "change": quote.get("change"),
        "change_percent": quote.get("change_pct"),
        "currency": "INR",
    }


@mcp.tool()
def get_mutual_fund_nav(scheme_code: str) -> dict:
    rows = _load_amfi_rows()
    if scheme_code.isdigit():
        for row in rows:
            if row["scheme_code"] == scheme_code:
                return row
    return mutual_fund_nav_lookup(scheme_code, direct_only=False, growth_only=False)


@mcp.tool()
def search_mutual_fund(query: str) -> dict:
    return mutual_fund_search(query, limit=10, direct_only=False, growth_only=False)


@mcp.tool()
def fire_corpus_calculator(
    monthly_expenses: float,
    current_age: int,
    target_retire_age: int,
    inflation_pct: float = 6.0,
) -> dict:
    years = target_retire_age - current_age
    if years <= 0:
        return {"error": "Target retirement age must be greater than current age"}

    annual_exp_now = monthly_expenses * 12
    annual_exp_retire = annual_exp_now * ((1 + inflation_pct / 100) ** years)
    corpus_needed = annual_exp_retire / 0.035
    r = 0.12 / 12
    n = years * 12
    sip = corpus_needed / ((((1 + r) ** n - 1) / r) * (1 + r))

    return {
        "corpus_needed": round(corpus_needed),
        "expenses_at_retirement": round(annual_exp_retire / 12),
        "monthly_sip_needed": round(sip),
        "years_to_retire": years,
        "annual_exp_today": round(annual_exp_now),
    }


@mcp.tool()
def calculate_fire_number(
    monthly_expenses: float,
    inflation_rate: float = 6.0,
    withdrawal_rate: float = 4.0,
    years_to_retirement: int = 20,
) -> dict:
    annual_expenses_now = monthly_expenses * 12
    annual_expenses_future = annual_expenses_now * ((1 + inflation_rate / 100) ** years_to_retirement)
    fire_corpus = annual_expenses_future / (withdrawal_rate / 100)

    return {
        "current_annual_expenses": round(annual_expenses_now),
        "future_annual_expenses": round(annual_expenses_future),
        "fire_corpus_required": round(fire_corpus),
        "fire_corpus_in_crore": round(fire_corpus / 1e7, 2),
        "withdrawal_rate_used": withdrawal_rate,
        "inflation_rate_used": inflation_rate,
        "years_to_retirement": years_to_retirement,
    }


@mcp.tool()
def sip_calculator(
    monthly_sip: float,
    annual_return_pct: float,
    years: int,
) -> dict:
    months = years * 12
    if months <= 0:
        return {"error": "Years must be greater than 0"}

    rate = (annual_return_pct / 100) / 12
    if rate == 0:
        future_value = monthly_sip * months
    else:
        future_value = monthly_sip * (((1 + rate) ** months - 1) / rate) * (1 + rate)

    invested = monthly_sip * months
    return {
        "future_value": round(future_value),
        "total_invested": round(invested),
        "wealth_gained": round(future_value - invested),
        "return_multiple": round((future_value / invested), 2) if invested else 0,
    }


@mcp.tool()
def goal_sip_planner(
    target_amount: float,
    years: int,
    annual_return_pct: float = 12.0,
    current_corpus: float = 0,
) -> dict:
    months = years * 12
    if months <= 0:
        return {"error": "Years must be greater than 0"}

    monthly_rate = (annual_return_pct / 100) / 12
    future_value_of_current = current_corpus * ((1 + monthly_rate) ** months)
    gap = max(0, target_amount - future_value_of_current)

    if monthly_rate == 0:
        monthly_sip_needed = gap / months
    else:
        annuity_factor = (((1 + monthly_rate) ** months) - 1) / monthly_rate * (1 + monthly_rate)
        monthly_sip_needed = gap / annuity_factor if annuity_factor else 0

    total_future_value = future_value_of_current + (
        gap if monthly_rate == 0 else monthly_sip_needed * annuity_factor
    )
    total_invested = current_corpus + (monthly_sip_needed * months)

    return {
        "target_amount": round(target_amount),
        "years": years,
        "assumed_return_pct": annual_return_pct,
        "current_corpus": round(current_corpus),
        "future_value_of_current_corpus": round(future_value_of_current),
        "monthly_sip_needed": round(monthly_sip_needed),
        "total_invested": round(total_invested),
        "expected_future_value": round(total_future_value),
    }


@mcp.tool()
def calculate_sip_for_corpus(
    target_corpus: float,
    years: int,
    expected_return: float = 12.0,
    existing_investment: float = 0.0,
) -> dict:
    return goal_sip_planner(
        target_amount=target_corpus,
        years=years,
        annual_return_pct=expected_return,
        current_corpus=existing_investment,
    )


@mcp.tool()
def calculate_retirement_readiness(
    age: int,
    monthly_income: float,
    monthly_expenses: float,
    existing_investments: float,
    monthly_sip: float,
    target_retirement_age: int = 60,
    expected_return: float = 12.0,
    inflation_rate: float = 6.0,
) -> dict:
    years_left = target_retirement_age - age
    months = years_left * 12
    r = expected_return / 100 / 12

    fv_existing = existing_investments * ((1 + r) ** months)
    fv_sip = monthly_sip * (((1 + r) ** months - 1) / r) if r else monthly_sip * months
    total_corpus = fv_existing + fv_sip

    annual_exp_future = (monthly_expenses * 12) * ((1 + inflation_rate / 100) ** years_left)
    fire_corpus = annual_exp_future / 0.04

    gap = fire_corpus - total_corpus
    on_track = gap <= 0

    return {
        "projected_corpus": round(total_corpus),
        "projected_corpus_crore": round(total_corpus / 1e7, 2),
        "fire_corpus_required": round(fire_corpus),
        "fire_corpus_crore": round(fire_corpus / 1e7, 2),
        "gap_or_surplus": round(abs(gap)),
        "on_track": on_track,
        "status": "On Track" if on_track else "Gap Exists",
        "years_to_retirement": years_left,
        "monthly_savings_rate": round(((monthly_income - monthly_expenses) / monthly_income) * 100, 1)
        if monthly_income
        else 0,
    }


@mcp.tool()
def lumpsum_growth_calculator(
    lump_sum: float,
    years: int,
    annual_return_pct: float = 12.0,
) -> dict:
    if years <= 0:
        return {"error": "Years must be greater than 0"}

    future_value = lump_sum * ((1 + annual_return_pct / 100) ** years)
    return {
        "lump_sum": round(lump_sum),
        "years": years,
        "assumed_return_pct": annual_return_pct,
        "future_value": round(future_value),
        "wealth_gained": round(future_value - lump_sum),
    }


@mcp.tool()
def emergency_fund_target(
    monthly_expenses: float,
    months: int = 6,
    current_buffer: float = 0,
) -> dict:
    if months <= 0:
        return {"error": "Months must be greater than 0"}

    target = monthly_expenses * months
    gap = max(0, target - current_buffer)
    return {
        "monthly_expenses": round(monthly_expenses),
        "recommended_months": months,
        "target_emergency_fund": round(target),
        "current_buffer": round(current_buffer),
        "gap": round(gap),
        "suggested_monthly_build_up_12_months": round(gap / 12) if gap else 0,
    }


@mcp.tool()
def asset_allocation_recommender(
    age: int,
    risk_profile: str = "moderate",
    goal: str = "wealth_creation",
) -> dict:
    risk = risk_profile.strip().lower() if risk_profile else "moderate"
    goal_normalized = goal.strip().lower() if goal else "wealth_creation"

    equity = max(30, min(80, 110 - age))
    if risk == "conservative":
        equity -= 15
    elif risk == "aggressive":
        equity += 10

    if any(keyword in goal_normalized for keyword in ("retire", "wealth", "long")):
        equity += 5
    elif any(keyword in goal_normalized for keyword in ("capital", "preservation", "income")):
        equity -= 10

    equity = max(20, min(85, equity))
    gold = 10 if age < 45 else 8
    cash = 5
    debt = max(5, 100 - equity - gold - cash)

    return {
        "age": age,
        "risk_profile": risk,
        "goal": goal,
        "allocation": {
            "equity_pct": equity,
            "debt_pct": debt,
            "gold_pct": gold,
            "cash_pct": cash,
        },
        "sample_mix": [
            f"Equity {equity}%: broad-market index funds / diversified equity funds",
            f"Debt {debt}%: PPF, EPF, debt funds, short-duration fixed income",
            f"Gold {gold}%: SGB or gold ETF",
            f"Cash {cash}%: savings / liquid fund buffer",
        ],
    }


@mcp.tool()
def emi_calculator(
    loan_amount: float,
    annual_interest_pct: float,
    years: int,
) -> dict:
    months = years * 12
    if months <= 0:
        return {"error": "Years must be greater than 0"}

    monthly_rate = annual_interest_pct / 1200
    if monthly_rate == 0:
        emi = loan_amount / months
    else:
        emi = loan_amount * monthly_rate * ((1 + monthly_rate) ** months) / (((1 + monthly_rate) ** months) - 1)

    total_payment = emi * months
    return {
        "loan_amount": round(loan_amount),
        "annual_interest_pct": annual_interest_pct,
        "years": years,
        "monthly_emi": round(emi),
        "total_interest": round(total_payment - loan_amount),
        "total_payment": round(total_payment),
    }


@mcp.tool()
def calculate_loan_emi(
    principal: float,
    annual_rate: float,
    tenure_years: int,
) -> dict:
    return emi_calculator(
        loan_amount=principal,
        annual_interest_pct=annual_rate,
        years=tenure_years,
    )


@mcp.tool()
def calculate_compound_interest(
    principal: float,
    annual_rate: float,
    years: int,
    compounds_per_year: int = 12,
) -> dict:
    r = annual_rate / 100 / compounds_per_year
    n = compounds_per_year * years
    fv = principal * ((1 + r) ** n)
    profit = fv - principal
    return {
        "principal": round(principal),
        "future_value": round(fv),
        "total_profit": round(profit),
        "return_x": round(fv / principal, 2) if principal else 0,
        "years": years,
        "annual_rate": annual_rate,
    }


@mcp.tool()
def tax_calculator(
    annual_income: float,
    regime: str = "compare",
    investments_80c: float = 0,
    deductions_80d: float = 0,
    nps_80ccd: float = 0,
    hra_exempt: float = 0,
    home_loan_interest: float = 0,
) -> dict:
    def _old(income: float, deductions: float) -> float:
        std_ded = 50_000
        taxable = max(0, income - std_ded - deductions)
        if taxable <= 250_000:
            return 0.0
        if taxable <= 500_000:
            return (taxable - 250_000) * 0.05
        if taxable <= 1_000_000:
            return 12_500 + (taxable - 500_000) * 0.20
        return 112_500 + (taxable - 1_000_000) * 0.30

    def _new(income: float) -> float:
        std_ded = 75_000
        taxable = max(0, income - std_ded)
        slabs = [
            (300_000, 0.00),
            (700_000, 0.05),
            (1_000_000, 0.10),
            (1_200_000, 0.15),
            (1_500_000, 0.20),
            (float("inf"), 0.30),
        ]
        tax = 0.0
        previous_limit = 0.0
        for limit, rate in slabs:
            if taxable <= previous_limit:
                break
            tax += (min(taxable, limit) - previous_limit) * rate
            previous_limit = limit
        return tax

    def _add_cess(tax_value: float) -> float:
        return round(tax_value * 1.04, 2)

    deductions = (
        min(investments_80c, 150_000)
        + min(deductions_80d, 25_000)
        + min(nps_80ccd, 50_000)
        + hra_exempt
        + min(home_loan_interest, 200_000)
    )

    result: dict[str, Any] = {}

    if regime in ("old", "compare"):
        old_tax = _add_cess(_old(annual_income, deductions))
        result["old_regime"] = {
            "tax": old_tax,
            "effective_rate": round((old_tax / annual_income) * 100, 1) if annual_income else 0,
            "deductions_used": round(deductions),
            "in_hand_annual": round(annual_income - old_tax),
        }

    if regime in ("new", "compare"):
        new_tax = _add_cess(_new(annual_income))
        result["new_regime"] = {
            "tax": new_tax,
            "effective_rate": round((new_tax / annual_income) * 100, 1) if annual_income else 0,
            "in_hand_annual": round(annual_income - new_tax),
        }

    if regime == "compare":
        old_tax = result["old_regime"]["tax"]
        new_tax = result["new_regime"]["tax"]
        result["recommendation"] = "old" if old_tax < new_tax else "new"
        result["savings"] = round(abs(old_tax - new_tax))
        result["verdict"] = (
            f"{'Old' if old_tax < new_tax else 'New'} regime saves you "
            f"₹{round(abs(old_tax - new_tax)):,}/year"
        )

    return result


@mcp.tool()
def calculate_income_tax(
    annual_income: float,
    regime: str = "new",
    deductions_80c: float = 0,
    deductions_80d: float = 0,
    nps_deduction: float = 0,
    hra_exemption: float = 0,
    home_loan_interest: float = 0,
) -> dict:
    regime_key = regime.lower().strip()
    if regime_key == "old":
        old_result = tax_calculator(
            annual_income=annual_income,
            regime="old",
            investments_80c=deductions_80c,
            deductions_80d=deductions_80d,
            nps_80ccd=nps_deduction,
            hra_exempt=hra_exemption,
            home_loan_interest=home_loan_interest,
        )["old_regime"]
        return {
            "regime": "old",
            "gross_income": round(annual_income),
            "taxable_income": max(
                0,
                round(
                    annual_income
                    - 50_000
                    - min(deductions_80c, 150_000)
                    - min(nps_deduction, 50_000)
                    - hra_exemption
                    - min(home_loan_interest, 200_000)
                    - min(deductions_80d, 25_000)
                ),
            ),
            "total_tax": old_result["tax"],
            "effective_rate_pct": old_result["effective_rate"],
        }

    new_result = tax_calculator(annual_income=annual_income, regime="new")["new_regime"]
    return {
        "regime": "new",
        "gross_income": round(annual_income),
        "taxable_income": max(0, round(annual_income - 75_000)),
        "total_tax": new_result["tax"],
        "effective_rate_pct": new_result["effective_rate"],
    }


@mcp.tool()
def compare_tax_regimes(
    annual_income: float,
    deductions_80c: float = 0,
    deductions_80d: float = 0,
    nps_deduction: float = 0,
    hra_exemption: float = 0,
    home_loan_interest: float = 0,
) -> dict:
    comparison = tax_calculator(
        annual_income=annual_income,
        regime="compare",
        investments_80c=deductions_80c,
        deductions_80d=deductions_80d,
        nps_80ccd=nps_deduction,
        hra_exempt=hra_exemption,
        home_loan_interest=home_loan_interest,
    )
    return {
        "old_regime_tax": comparison["old_regime"]["tax"],
        "new_regime_tax": comparison["new_regime"]["tax"],
        "saving": comparison["savings"],
        "recommended": comparison["recommendation"],
        "recommendation": comparison["verdict"],
        "old_effective_rate": comparison["old_regime"]["effective_rate"],
        "new_effective_rate": comparison["new_regime"]["effective_rate"],
    }


@mcp.tool()
def tax_saving_options(
    annual_income: float,
    already_invested_80c: float = 0,
    has_nps: bool = False,
    has_health_insurance: bool = False,
) -> dict:
    options = []
    remaining_80c = max(0, 150_000 - already_invested_80c)

    if remaining_80c > 0:
        tax_rate = 0.30 if annual_income > 1_000_000 else 0.20 if annual_income > 500_000 else 0.05
        options.append(
            {
                "option": "ELSS Mutual Fund",
                "section": "80C",
                "invest_amount": remaining_80c,
                "tax_saved": round(remaining_80c * tax_rate),
                "lock_in": "3 years",
                "returns": "Market linked",
                "priority": 1,
                "action": f"Start an ELSS SIP of about ₹{round(remaining_80c / 12):,}/month",
            }
        )
        options.append(
            {
                "option": "PPF",
                "section": "80C",
                "invest_amount": min(remaining_80c, 150_000),
                "tax_saved": round(min(remaining_80c, 150_000) * tax_rate),
                "lock_in": "15 years",
                "returns": "Government backed",
                "priority": 2,
                "action": "Use PPF if you want safe long-term debt allocation",
            }
        )

    if not has_nps:
        nps_amount = 50_000
        tax_rate = 0.30 if annual_income > 1_000_000 else 0.20
        options.append(
            {
                "option": "NPS Tier 1",
                "section": "80CCD(1B)",
                "invest_amount": nps_amount,
                "tax_saved": round(nps_amount * tax_rate),
                "lock_in": "Till age 60",
                "returns": "Market linked",
                "priority": 1,
                "action": "Add NPS if you want extra deduction beyond 80C",
            }
        )

    if not has_health_insurance:
        options.append(
            {
                "option": "Health Insurance Premium",
                "section": "80D",
                "invest_amount": 25_000,
                "tax_saved": round(25_000 * 0.20),
                "lock_in": "None",
                "returns": "Protection",
                "priority": 1,
                "action": "Buy a base health policy and claim 80D deduction",
            }
        )

    total_additional_saving = sum(option["tax_saved"] for option in options)
    return {
        "options": options,
        "total_additional_saving": total_additional_saving,
        "message": f"You can save about ₹{total_additional_saving:,} more in taxes this year",
    }


@mcp.tool()
def insurance_checker(
    annual_income: float,
    age: int,
    has_term_insurance: bool = False,
    existing_term_cover: float = 0,
    has_health_insurance: bool = False,
    existing_health_cover: float = 0,
    dependents: int = 0,
) -> dict:
    recommended_term = annual_income * 12
    term_gap = max(0, recommended_term - existing_term_cover)
    recommended_health = 1_000_000 if dependents <= 1 else 1_500_000
    health_gap = max(0, recommended_health - existing_health_cover)
    term_premium_est = round((recommended_term / 1_000_000) * (age * 80)) if term_gap > 0 else 0
    health_premium_est = round(recommended_health * 0.005) if health_gap > 0 else 0

    issues = []
    actions = []

    if term_gap > 0 or not has_term_insurance:
        issues.append(
            f"Term cover gap: ₹{term_gap:,.0f} "
            f"(recommended ₹{recommended_term:,.0f}, existing ₹{existing_term_cover:,.0f})"
        )
        actions.append(
            {
                "action": f"Buy or top up to about ₹{recommended_term:,.0f} of term cover",
                "premium": f"~₹{term_premium_est:,}/year",
                "urgency": "High",
            }
        )

    if health_gap > 0 or not has_health_insurance:
        issues.append(f"Health cover gap: ₹{health_gap:,.0f}")
        actions.append(
            {
                "action": f"Buy a health policy of about ₹{recommended_health:,.0f}",
                "premium": f"~₹{health_premium_est:,}/year",
                "urgency": "High",
            }
        )

    if not issues:
        issues = ["Insurance coverage looks adequate"]

    return {
        "issues": issues,
        "actions": actions,
        "recommended_term_cover": recommended_term,
        "recommended_health_cover": recommended_health,
        "monthly_premium_budget": round((term_premium_est + health_premium_est) / 12),
    }


@mcp.tool()
def calculate_financial_health_score(
    age: int,
    monthly_income: float,
    monthly_expenses: float,
    existing_investments: float,
    monthly_emi: float = 0,
    has_emergency_fund: bool = False,
    emergency_fund_months: float = 0,
    has_term_insurance: bool = False,
    has_health_insurance: bool = False,
) -> dict:
    score = 0
    feedback = []

    savings = monthly_income - monthly_expenses - monthly_emi
    savings_rate = (savings / monthly_income) * 100 if monthly_income > 0 else 0
    if savings_rate >= 30:
        score += 25
        feedback.append("Excellent savings rate")
    elif savings_rate >= 20:
        score += 18
        feedback.append("Good savings rate, but there is room to improve")
    elif savings_rate >= 10:
        score += 10
        feedback.append("Savings rate is low and should improve")
    else:
        feedback.append("Savings rate is critically low")

    if emergency_fund_months >= 6:
        score += 20
        feedback.append("Emergency fund is solid")
    elif emergency_fund_months >= 3:
        score += 12
        feedback.append("Emergency fund exists but should reach 6 months")
    elif has_emergency_fund:
        score += 5
        feedback.append("Emergency fund exists but is still too small")
    else:
        feedback.append("No emergency fund in place")

    target_investments = age * (monthly_income * 12) / 10
    investment_ratio = (existing_investments / target_investments) if target_investments > 0 else 0
    if investment_ratio >= 1.0:
        score += 20
        feedback.append("Investments are on track for age and income")
    elif investment_ratio >= 0.6:
        score += 13
        feedback.append("Investments are slightly behind")
    elif investment_ratio >= 0.3:
        score += 7
        feedback.append("Investments are significantly behind")
    else:
        feedback.append("Investments are very low for current income and age")

    debt_ratio = (monthly_emi / monthly_income) * 100 if monthly_income > 0 else 0
    if debt_ratio == 0:
        score += 20
        feedback.append("No EMI burden")
    elif debt_ratio <= 20:
        score += 15
        feedback.append("EMI load is healthy")
    elif debt_ratio <= 35:
        score += 8
        feedback.append("EMI load is manageable but worth watching")
    else:
        feedback.append("EMI burden is too high")

    insurance_score = 0
    if has_term_insurance:
        insurance_score += 8
        feedback.append("Term insurance exists")
    else:
        feedback.append("Term insurance is missing")
    if has_health_insurance:
        insurance_score += 7
        feedback.append("Health insurance exists")
    else:
        feedback.append("Health insurance is missing")
    score += insurance_score

    if score >= 80:
        grade = "A"
    elif score >= 65:
        grade = "B"
    elif score >= 50:
        grade = "C"
    elif score >= 35:
        grade = "D"
    else:
        grade = "F"

    return {
        "total_score": score,
        "max_score": 100,
        "grade": grade,
        "savings_rate_pct": round(savings_rate, 1),
        "debt_ratio_pct": round(debt_ratio, 1),
        "feedback": feedback,
        "top_priority": feedback[0] if feedback else "No major issues detected",
    }


@mcp.tool()
def finance_web_search(query: str, limit: int = 5) -> dict:
    query = query.strip()
    if not query:
        return {"error": "Query is required"}

    try:
        result = _google_news_search(f"{query} finance investing india", limit=limit, days=30)
    except Exception as exc:
        return {"query": query, "provider": "error", "error": str(exc), "results": []}

    return {"query": query, **result}


@mcp.tool()
def stock_news_search(query: str, limit: int = 5, days: int = 14) -> dict:
    query = query.strip()
    if not query:
        return {"error": "Query is required"}

    try:
        result = _google_news_search(
            f"{query} stock OR share OR market OR nse OR bse",
            limit=limit,
            days=days,
        )
    except Exception as exc:
        return {"query": query, "provider": "error", "error": str(exc), "results": []}

    return {"query": query, **result}


@mcp.tool()
def stock_symbol_search(query: str, limit: int = 5) -> dict:
    query = query.strip()
    if not query:
        return {"error": "Query is required"}

    try:
        matches = _search_nse_symbols(query, limit=limit)
    except Exception as exc:
        return {"query": query, "error": str(exc), "results": []}

    return {"query": query, "results": matches, "count": len(matches)}


@mcp.tool()
def market_index_snapshot(index_name: str = "NIFTY 50") -> dict:
    data = _nse_get_json("api/allIndices", {})
    target = _normalize_text(index_name)
    rows = data.get("data", [])

    exact_match = None
    partial_match = None
    for row in rows:
        normalized_index = _normalize_text(str(row.get("index", "")))
        if normalized_index == target:
            exact_match = row
            break
        if target and target in normalized_index and partial_match is None:
            partial_match = row

    match = exact_match or partial_match
    if not match:
        return {"error": f"Index '{index_name}' was not found"}

    return {
        "requested_index": index_name,
        "index": match.get("index"),
        "last": _as_float(match.get("last")),
        "change": _as_float(match.get("variation")),
        "change_pct": _as_float(match.get("percentChange")),
        "open": _as_float(match.get("open")),
        "high": _as_float(match.get("high")),
        "low": _as_float(match.get("low")),
        "previous_close": _as_float(match.get("previousClose")),
        "year_high": _as_float(match.get("yearHigh")),
        "year_low": _as_float(match.get("yearLow")),
        "pe": _as_float(match.get("pe")),
        "pb": _as_float(match.get("pb")),
        "declines": match.get("declines"),
        "advances": match.get("advances"),
    }


@mcp.tool()
def stock_price_checker(query: str) -> dict:
    return stock_quote(query)


@mcp.tool()
def stock_quote(symbol: str) -> dict:
    try:
        normalized_symbol, match = _resolve_stock_symbol(symbol)
        data = _nse_get_json("api/quote-equity", {"symbol": normalized_symbol})
    except Exception as exc:
        return {"error": str(exc), "query": symbol}

    price_info = data.get("priceInfo", {})
    security_info = data.get("securityInfo", {})
    metadata = data.get("metadata", {})

    last_price = _as_float(price_info.get("lastPrice")) or 0
    issued_size = _as_float(security_info.get("issuedSize"))
    market_cap = round(last_price * issued_size) if issued_size else None
    high_low = price_info.get("intraDayHighLow", {})
    week_high_low = price_info.get("weekHighLow", {})

    return {
        "query": symbol,
        "symbol": normalized_symbol,
        "resolved_from_search": bool(match),
        "company_name": data.get("info", {}).get("companyName"),
        "last_price": last_price,
        "change": _as_float(price_info.get("change")) or 0,
        "change_pct": _as_float(price_info.get("pChange")) or 0,
        "previous_close": _as_float(price_info.get("previousClose")),
        "open": _as_float(price_info.get("open")),
        "day_high": _as_float(high_low.get("max")),
        "day_low": _as_float(high_low.get("min")),
        "week_52_high": _as_float(week_high_low.get("max")),
        "week_52_low": _as_float(week_high_low.get("min")),
        "industry": metadata.get("industry"),
        "pe_ratio": _as_float(metadata.get("pdSymbolPe")),
        "market_cap_approx": market_cap,
        "last_update_time": metadata.get("lastUpdateTime"),
    }


@mcp.tool()
def stock_fundamentals(symbol: str) -> dict:
    try:
        normalized_symbol, match = _resolve_stock_symbol(symbol)
        data = _nse_get_json("api/quote-equity", {"symbol": normalized_symbol})
        trade_data = _nse_get_json("api/quote-equity", {"symbol": normalized_symbol, "section": "trade_info"})
    except Exception as exc:
        return {"error": str(exc), "query": symbol}

    price_info = data.get("priceInfo", {})
    metadata = data.get("metadata", {})
    security_info = data.get("securityInfo", {})
    delivery = trade_data.get("securityWiseDP", {})
    order_book = trade_data.get("marketDeptOrderBook", {})
    issued_size = _as_float(security_info.get("issuedSize"))
    last_price = _as_float(price_info.get("lastPrice")) or 0

    return {
        "query": symbol,
        "symbol": normalized_symbol,
        "resolved_from_search": bool(match),
        "company_name": data.get("info", {}).get("companyName"),
        "industry": metadata.get("industry"),
        "series": metadata.get("series"),
        "listing_date": metadata.get("listingDate"),
        "face_value": _as_float(security_info.get("faceValue")),
        "pe_ratio": _as_float(metadata.get("pdSymbolPe")),
        "sector_pe": _as_float(metadata.get("pdSectorPe")),
        "market_cap_approx": round(last_price * issued_size) if issued_size else None,
        "delivery_quantity": _as_float(delivery.get("deliveryQuantity")),
        "delivery_pct": _as_float(delivery.get("deliveryToTradedQuantity")),
        "traded_quantity": _as_float(delivery.get("quantityTraded")),
        "total_buy_quantity": _as_float(order_book.get("totalBuyQuantity")),
        "total_sell_quantity": _as_float(order_book.get("totalSellQuantity")),
    }


@mcp.tool()
def stock_performance(symbol: str, period: str = "6mo") -> dict:
    try:
        normalized_symbol, _ = _resolve_stock_symbol(symbol)
        chart = _yahoo_chart(normalized_symbol, period=period)
        closes = chart.get("indicators", {}).get("quote", [{}])[0].get("close", [])
        valid_closes = [value for value in closes if value is not None]
        if len(valid_closes) < 2:
            raise ValueError("Not enough price history found")

        start_price = float(valid_closes[0])
        current_price = float(valid_closes[-1])
        absolute_change = current_price - start_price
        return_pct = (absolute_change / start_price) * 100 if start_price else 0
        meta = chart.get("meta", {})

        return {
            "query": symbol,
            "symbol": normalized_symbol,
            "period": period,
            "start_price": round(start_price, 2),
            "current_price": round(current_price, 2),
            "absolute_change": round(absolute_change, 2),
            "return_pct": round(return_pct, 2),
            "day_high": meta.get("regularMarketDayHigh"),
            "day_low": meta.get("regularMarketDayLow"),
            "week_52_high": meta.get("fiftyTwoWeekHigh"),
            "week_52_low": meta.get("fiftyTwoWeekLow"),
        }
    except Exception:
        quote = stock_quote(symbol)
        previous_close = quote.get("previous_close")
        current_price = quote.get("last_price") or 0
        start_price = previous_close or current_price
        absolute_change = current_price - start_price
        return_pct = (absolute_change / start_price) * 100 if start_price else 0

        return {
            "query": symbol,
            "symbol": quote.get("symbol"),
            "period": "1d_fallback",
            "start_price": round(start_price, 2),
            "current_price": round(current_price, 2),
            "absolute_change": round(absolute_change, 2),
            "return_pct": round(return_pct, 2),
            "day_high": quote.get("day_high"),
            "day_low": quote.get("day_low"),
            "week_52_high": quote.get("week_52_high"),
            "week_52_low": quote.get("week_52_low"),
        }


@mcp.tool()
def mutual_fund_search(
    query: str,
    limit: int = 5,
    direct_only: bool = True,
    growth_only: bool = True,
) -> dict:
    matches, relaxed_filters = _find_scheme_matches(
        query,
        limit=limit,
        direct_only=direct_only,
        growth_only=growth_only,
    )
    return {
        "query": query,
        "filters_relaxed": relaxed_filters,
        "results": matches,
        "count": len(matches),
    }


@mcp.tool()
def mutual_fund_nav_lookup(
    query: str,
    direct_only: bool = True,
    growth_only: bool = True,
) -> dict:
    matches, relaxed_filters = _find_scheme_matches(
        query,
        limit=3,
        direct_only=direct_only,
        growth_only=growth_only,
    )
    if not matches:
        return {"error": f"No mutual fund found for '{query}'"}

    best_match = matches[0]
    return {
        "query": query,
        "filters_relaxed": relaxed_filters,
        "best_match": best_match,
        "alternatives": matches[1:],
    }


@mcp.tool()
def mutual_fund_compare(
    schemes: list[str],
    direct_only: bool = True,
    growth_only: bool = True,
) -> dict:
    comparisons = []
    missing = []

    for query in schemes:
        matches, relaxed_filters = _find_scheme_matches(
            query,
            limit=1,
            direct_only=direct_only,
            growth_only=growth_only,
        )
        if not matches:
            missing.append(query)
            continue
        comparisons.append(
            {
                "query": query,
                "filters_relaxed": relaxed_filters,
                **matches[0],
            }
        )

    return {
        "schemes_requested": schemes,
        "comparisons": comparisons,
        "missing": missing,
    }


@mcp.tool()
def calculate_xirr(
    investments: dict,
    assumed_return_pct: float = 12.0,
) -> dict:
    flat_investments = _flatten_investments(investments)
    total = sum(float(value) for value in flat_investments.values())
    if total == 0:
        return {"error": "No investments found"}

    xirr_estimate = assumed_return_pct - 1.5
    return {
        "total_portfolio_value": round(total),
        "estimated_xirr": round(xirr_estimate, 1),
        "fund_count": len(flat_investments),
        "breakdown": {
            key: {"value": value, "pct": round((float(value) / total) * 100, 1)}
            for key, value in flat_investments.items()
        },
        "note": "Use transaction history later for exact XIRR",
    }


@mcp.tool()
def investment_mix_analyzer(investments: dict) -> dict:
    flat_investments = _flatten_investments(investments)
    total = sum(float(value) for value in flat_investments.values())
    if total <= 0:
        return {"error": "No investments found"}

    by_asset_class = {"equity": 0.0, "debt": 0.0, "gold": 0.0, "cash": 0.0}
    holding_breakdown = []

    for holding_name, raw_value in flat_investments.items():
        value = float(raw_value)
        asset_class = _asset_class_for_holding(holding_name)
        by_asset_class[asset_class] += value
        holding_breakdown.append(
            {
                "holding": holding_name,
                "value": round(value),
                "asset_class": asset_class,
                "pct_of_portfolio": round((value / total) * 100, 1),
            }
        )

    top_holdings = sorted(
        holding_breakdown,
        key=lambda item: item["value"],
        reverse=True,
    )[:3]
    top_3_concentration = round(sum(item["pct_of_portfolio"] for item in top_holdings), 1)

    return {
        "total_portfolio_value": round(total),
        "asset_allocation": {
            asset_class: {
                "value": round(value),
                "pct": round((value / total) * 100, 1),
            }
            for asset_class, value in by_asset_class.items()
        },
        "top_holdings": top_holdings,
        "top_3_concentration_pct": top_3_concentration,
        "holding_breakdown": holding_breakdown,
    }


@mcp.tool()
def check_fund_overlap(fund_names: list) -> dict:
    large_cap_keywords = ["large cap", "bluechip", "top 100", "nifty", "sensex", "flexi", "focused"]
    mid_cap_keywords = ["mid cap", "midcap", "emerging"]
    small_cap_keywords = ["small cap", "smallcap"]

    large_cap_funds = [fund for fund in fund_names if any(keyword in fund.lower() for keyword in large_cap_keywords)]
    mid_cap_funds = [fund for fund in fund_names if any(keyword in fund.lower() for keyword in mid_cap_keywords)]
    small_cap_funds = [fund for fund in fund_names if any(keyword in fund.lower() for keyword in small_cap_keywords)]

    overlaps = []
    if len(large_cap_funds) > 1:
        overlaps.append(
            {
                "funds": large_cap_funds,
                "overlap_pct": 65,
                "issue": "High overlap in large-cap exposure",
                "action": "Keep one diversified large-cap or index strategy and consolidate the rest",
            }
        )
    if len(mid_cap_funds) > 1:
        overlaps.append(
            {
                "funds": mid_cap_funds,
                "overlap_pct": 55,
                "issue": "Mid-cap funds likely own many of the same stocks",
                "action": "Reduce duplicate mid-cap exposure",
            }
        )
    if len(small_cap_funds) > 1:
        overlaps.append(
            {
                "funds": small_cap_funds,
                "overlap_pct": 50,
                "issue": "Small-cap overlap may increase volatility without adding diversification",
                "action": "Keep the strongest one and simplify",
            }
        )

    return {
        "total_funds": len(fund_names),
        "overlaps": overlaps,
        "is_diversified": len(overlaps) == 0,
        "recommendation": "Consolidate to 3-4 funds maximum" if len(fund_names) > 4 else "Fund count looks manageable",
    }


@mcp.tool()
def benchmark_comparison(
    portfolio_xirr: float,
    benchmark: str = "Nifty50",
) -> dict:
    benchmarks = {
        "Nifty50": 14.2,
        "Nifty500": 13.8,
        "SensexTRI": 13.9,
    }
    benchmark_return = benchmarks.get(benchmark, 14.2)
    alpha = portfolio_xirr - benchmark_return

    return {
        "portfolio_xirr": portfolio_xirr,
        "benchmark": benchmark,
        "benchmark_return": benchmark_return,
        "alpha": round(alpha, 1),
        "verdict": "Outperforming" if alpha > 0 else "Underperforming",
        "recommendation": (
            "Your active strategy is adding value."
            if alpha > 1
            else "A low-cost index fund may be a cleaner baseline."
        ),
    }


@mcp.tool()
def expense_ratio_checker(investments: dict) -> dict:
    flat_investments = _flatten_investments(investments)
    total = sum(float(value) for value in flat_investments.values())
    if total <= 0:
        return {"error": "No investments found"}

    index_keywords = ["index", "nifty", "sensex", "etf"]
    index_value = sum(
        float(value)
        for name, value in flat_investments.items()
        if any(keyword in name.lower() for keyword in index_keywords)
    )
    active_value = total - index_value
    annual_cost = (active_value * 0.015) + (index_value * 0.001)

    return {
        "total_portfolio": round(total),
        "estimated_annual_cost": round(annual_cost),
        "avg_expense_ratio": round((annual_cost / total) * 100, 2),
        "active_funds_value": round(active_value),
        "index_funds_value": round(index_value),
        "recommendation": (
            f"You pay about ₹{round(annual_cost):,}/year in fund expenses. "
            + (
                "Shift more to lower-cost index exposure."
                if active_value > index_value
                else "Your cost mix is already fairly efficient."
            )
        ),
    }


if __name__ == "__main__":
    mcp.run(transport="sse")


TASK = """
Analyse the fictional company Nova Motors.

Produce a balanced business report covering
financial performance, market opportunities,
risks and limitations.
"""

FACTS = {
    "company": "Nova Motors",
    "revenue_growth_pct": 12,
    "operating_margin_pct": 8,
    "debt_growth_pct": 20,
    "ev_demand_growth_pct": 9,
    "emissions_disclosure_complete": False
}

ROLES = {
    "research": (
        "You are a business research specialist. "
        "Organise the company facts and identify "
        "market opportunities and missing information."
    ),

    "financial": (
        "You are a financial analyst. "
        "Analyse revenue, profitability and debt."
    ),

    "risk": (
        "You are a senior risk specialist. "
        "Perform a detailed assessment of financial, "
        "operational and environmental risks."
    ),

    "report": (
        "You are a senior business report writer. "
        "Combine specialist findings into a balanced "
        "report. Address review feedback when provided."
    ),

    "review": (
        "You are an independent quality reviewer. "
        "Evaluate the report against the original facts. "
        "Check factual accuracy, completeness, "
        "unsupported claims and missing limitations."
    )
}

GUARDRAILS = """
Use only the supplied company facts.
Distinguish facts from interpretations.
Previous findings are analysis, not new evidence.
Do not invent missing information.
Do not provide investment recommendations.
"""

MAX_REPORT_ATTEMPTS = 3

DEBT_GROWTH_THRESHOLD = 15

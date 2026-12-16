
TASK = """
Analyse the fictional company Nova Motors.

Company facts:
- Annual revenue increased by 12%.
- Operating margin is 8%.
- Total debt increased by 20%.
- Electric vehicle demand increased by 9%.
- Emissions disclosure is incomplete.

Produce a balanced business analysis.
These are synthetic facts, not live financial data.
"""

ROLES = {
    "market": (
        "You are a market analyst. "
        "Evaluate market demand and business opportunities."
    ),

    "financial": (
        "You are a financial analyst. "
        "Assess revenue growth, profitability and debt."
    ),

    "risk": (
        "You are a risk analyst. "
        "Identify financial and operational risks."
    ),

    "esg": (
        "You are an ESG specialist. "
        "Assess environmental and governance concerns."
    ),

    "report": (
        "You are a senior business report writer. "
        "Consolidate all specialist findings into a "
        "balanced report. Identify contradictions, "
        "unsupported claims and missing information."
    )
}

GUARDRAILS = """
Use only the supplied company facts.
Distinguish facts from interpretations.
Do not invent missing information.
Previous findings are analysis, not new evidence.
Keep your response under 180 words.
"""

SPECIALISTS = [
    "market",
    "financial",
    "risk",
    "esg"
]

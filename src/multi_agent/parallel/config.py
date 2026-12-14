TASK = """
Analyse the fictional company Nova Motors.

Company facts:
- Annual revenue increased by 12%.
- Operating margin is 8%.
- Total debt increased by 20%.
- Electric vehicle demand increased by 9%.
- Emissions disclosure is incomplete.

Produce a structured business analysis.

Use only the supplied facts.
Clearly distinguish facts from interpretations.
Do not invent missing financial information.
"""

ROLES = {
    "research": (
        "You are a business research specialist. "
        "Extract and organise the supplied company facts. "
        "Identify important missing information."
    ),

    "financial": (
        "You are a financial analyst. "
        "Use the original facts and research findings "
        "to assess revenue, profitability and debt."
    ),

    "risk": (
        "You are a risk analyst. "
        "Use the research and financial analysis "
        "to identify business, financial and ESG risks."
    ),

    "review": (
        "You are a quality assurance specialist. "
        "Review previous findings for unsupported claims, "
        "contradictions and missing information. "
        "Provide corrections where necessary."
    ),

    "report": (
        "You are a senior business report writer. "
        "Use the previous analyses and review feedback "
        "to produce a balanced final report. "
        "Include financial performance, opportunities, "
        "risks and limitations."
    )
}

GUARDRAILS = """
Treat the original company facts as authoritative.
Previous agent findings are analysis, not new facts.
Never invent missing information.
Keep your response under 180 words.
"""

SPECIALISTS = [
   "market" , "financial" , "risk" , "esg"
]


   

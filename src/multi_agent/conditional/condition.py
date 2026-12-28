
import asyncio
import os
import json
import operator

from typing import Annotated, TypedDict, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, START, END

from src.multi_agent.conditional.config import (
    TASK,
    FACTS,
    ROLES,
    GUARDRAILS,
    MAX_REPORT_ATTEMPTS,
    DEBT_GROWTH_THRESHOLD
)


# 1. Define the shared graph state

class State(TypedDict):

    task: str

    facts: dict

    findings: Annotated[list[str], operator.add]

    completed: Annotated[list[str], operator.add]

    risk_required: bool

    report: str

    approved: bool

    feedback: str

    attempts: int

    status: Literal[
        "pending",
        "approved",
        "needs_manual_review"
    ]


# 2. Define structured reviewer output

class ReviewDecision(BaseModel):

    approved: bool = Field(
        description=(
            "True only if the report is accurate, "
            "complete and supported by supplied facts."
        )
    )

    feedback: str = Field(
        description=(
            "Explain the review decision and identify "
            "specific corrections if revision is required."
        )
    )


async def main():

    load_dotenv()

    # 3. Configure the shared model

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0,
        timeout=60,
        max_retries=2
    )


    # 4. Create specialised agents

    agents = {
        name: create_agent(
            model=model,
            system_prompt=role + GUARDRAILS,
        )
        for name, role in ROLES.items()
        if name != "review"
    }


    # 5. Configure the structured review model

    reviewer = model.with_structured_output(
        ReviewDecision,
        method="json_schema"
    )


    # 6. Construct shared agent context

    def build_context(state: State) -> str:

        return f"""
        Original task:
        {state["task"]}

        Company facts:
        {json.dumps(state["facts"], indent=2)}

        Previous specialist findings:
        {chr(10).join(state["findings"])}
        """


    # 7. Reusable agent invocation function

    async def ask(name: str, prompt: str) -> str:

        response = await agents[name].ainvoke({
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        })

        return str(
            response["messages"][-1].content
        )


    # 8. Research agent node

    async def research_node(state: State):

        text = await ask(
            "research",
            build_context(state)
        )

        return {
            "findings": [f"research: {text}"],
            "completed": ["research"]
        }


    # 9. Financial agent node

    async def financial_node(state: State):

        text = await ask(
            "financial",
            build_context(state)
        )

        facts = state["facts"]

        # Deterministic business policy

        risk_required = (
            facts["debt_growth_pct"]
            >= DEBT_GROWTH_THRESHOLD

            or

            not facts[
                "emissions_disclosure_complete"
            ]
        )

        return {
            "findings": [f"financial: {text}"],
            "completed": ["financial"],
            "risk_required": risk_required
        }


    # 10. Conditional router after financial analysis

    def route_after_financial(
        state: State
    ) -> Literal["risk", "report"]:

        if state["risk_required"]:

            print("\n[ROUTER] Additional risk analysis required")

            return "risk"

        print("\n[ROUTER] Skipping detailed risk analysis")

        return "report"


    # 11. Optional risk agent node

    async def risk_node(state: State):

        text = await ask(
            "risk",
            build_context(state)
        )

        return {
            "findings": [f"risk: {text}"],
            "completed": ["risk"]
        }


    # 12. Report generation node

    async def report_node(state: State):

        attempt = state["attempts"] + 1

        print(f"\n[REPORT] Attempt {attempt}")

        prompt = f"""
        {build_context(state)}

        Previous report:
        {state["report"] or "No previous report."}

        Reviewer feedback:
        {state["feedback"] or "No previous feedback."}

        Generate a complete business report.

        If feedback is provided, correct the previous
        report while preserving accurate information.
        """

        text = await ask("report", prompt)

        return {
            "report": text,
            "attempts": attempt,
            "completed": ["report"]
        }


    # 13. AI review node

    async def review_node(state: State):

        prompt = f"""
        Original task:
        {state["task"]}

        Authoritative company facts:
        {json.dumps(state["facts"], indent=2)}

        Generated report:
        {state["report"]}

        Review the report.

        Approval criteria:
        - All numerical claims match the supplied facts.
        - No unsupported factual claims.
        - Financial performance is discussed.
        - Market opportunities are discussed.
        - Relevant risks are discussed.
        - Missing information is acknowledged.

        Approve only if all criteria are satisfied.
        """

        decision = await reviewer.ainvoke([
            {
                "role": "system",
                "content": ROLES["review"] + GUARDRAILS
            },
            {
                "role": "user",
                "content": prompt
            }
        ])

        if decision.approved:

            status = "approved"

        elif state["attempts"] >= MAX_REPORT_ATTEMPTS:

            status = "needs_manual_review"

        else:

            status = "pending"

        return {
            "approved": decision.approved,
            "feedback": decision.feedback,
            "status": status,
            "completed": ["review"]
        }


    # 14. Conditional router after AI review

    def route_after_review(
        state: State
    ) -> Literal[
        "accept",
        "revise",
        "manual_review"
    ]:

        if state["approved"]:

            print("\n[ROUTER] Report approved")

            return "accept"

        if state["attempts"] >= MAX_REPORT_ATTEMPTS:

            print("\n[ROUTER] Maximum attempts reached")

            return "manual_review"

        print("\n[ROUTER] Report requires revision")

        return "revise"


    # 15. Create graph builder

    builder = StateGraph(State)


    # 16. Register all nodes

    builder.add_node(
        "research",
        research_node
    )

    builder.add_node(
        "financial",
        financial_node
    )

    builder.add_node(
        "risk",
        risk_node
    )

    builder.add_node(
        "report",
        report_node
    )

    builder.add_node(
        "review",
        review_node
    )


    # 17. Define fixed edges

    builder.add_edge(
        START,
        "research"
    )

    builder.add_edge(
        "research",
        "financial"
    )


    # 18. Define conditional risk routing

    builder.add_conditional_edges(
        "financial",
        route_after_financial,
        {
            "risk": "risk",
            "report": "report"
        }
    )


    # 19. Connect risk analysis to report

    builder.add_edge(
        "risk",
        "report"
    )


    # 20. Every generated report must be reviewed

    builder.add_edge(
        "report",
        "review"
    )


    # 21. Define conditional review routing

    builder.add_conditional_edges(
        "review",
        route_after_review,
        {
            "accept": END,
            "revise": "report",
            "manual_review": END
        }
    )


    # 22. Compile the graph

    graph = builder.compile()


    # 23. Prepare initial state

    initial: State = {
        "task": TASK,
        "facts": FACTS,
        "findings": [],
        "completed": [],
        "risk_required": False,
        "report": "",
        "approved": False,
        "feedback": "",
        "attempts": 0,
        "status": "pending"
    }


    # 24. Execute and stream updates

    print("\nConditional workflow started")

    final_report = ""
    final_status = "pending"

    async for update in graph.astream(
        initial,
        config={"recursion_limit": 30},
        stream_mode="updates"
    ):

        for name, result in update.items():

            print("\n" + "=" * 60)
            print(f"NODE: {name.upper()}")
            print("=" * 60)

            print(
                json.dumps(result, indent=2)
            )

            if name == "report":
                final_report = result["report"]

            if name == "review":
                final_status = result["status"]


    # 25. Display the final outcome

    print("\n" + "=" * 60)

    if final_status == "approved":

        print("APPROVED FINAL REPORT")

    else:

        print("UNAPPROVED DRAFT - MANUAL REVIEW REQUIRED")

    print("=" * 60)

    print(final_report)

    print(f"\nFinal status: {final_status}")


if __name__ == "__main__":

    asyncio.run(main())

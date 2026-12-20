import asyncio
import os
import operator

from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command


# 1. User task

TASK = """
Analyse the fictional company Nova Motors.

Company facts:
- Revenue increased by 12%.
- Operating margin is 8%.
- Debt increased by 20%.
- EV demand increased by 9%.
- Emissions disclosure is incomplete.

Discuss financial performance, market opportunities,
business risks and environmental concerns.

Produce a balanced final business report.
"""


# 2. Agent responsibilities

ROLES = {
    "market": (
        "Analyse market demand and business opportunities."
    ),

    "financial": (
        "Analyse revenue, profitability and debt."
    ),

    "risk": (
        "Identify financial and operational risks."
    ),

    "esg": (
        "Analyse environmental and governance concerns."
    ),

    "report": (
        "Consolidate the entire group discussion "
        "into a balanced final business report."
    )
}


SPECIALISTS = [
    "market",
    "financial",
    "risk",
    "esg"
]

MAX_TURNS = 8


# 3. Available routing destinations

Speaker = Literal[
    "market",
    "financial",
    "risk",
    "esg",
    "report"
]


# 4. Structured moderator response

class ModeratorDecision(BaseModel):

    next_agent: Speaker = Field(
        description="The most appropriate next speaker."
    )

    instruction: str = Field(
        description="Specific instruction for the selected agent."
    )

    reason: str = Field(
        description="Reason for selecting this agent."
    )


# 5. Shared workflow state

class State(TypedDict):

    task: str

    discussion: Annotated[list[str], operator.add]

    completed: Annotated[list[str], operator.add]

    instruction: str

    turns: int

    stop_reason: str

    report: str


async def main():

    load_dotenv()

    # 6. Configure the LLM

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0,
        timeout=60,
        max_retries=2
    )


    # 7. Create specialist agents

    agents = {
        name: create_agent(
            model=model,

            system_prompt=f"""
            You are the {name} agent.

            Your responsibility:
            {role}

            You are participating in an expert group chat.

            Use only the supplied company facts.

            Treat previous agent contributions as
            interpretations, not independently verified facts.

            Respond to relevant previous contributions.

            Challenge unsupported conclusions.

            Refine or extend existing analysis.

            Avoid unnecessary repetition.

            Acknowledge missing information and uncertainty.

            Keep your response concise.
            """
        )

        for name, role in ROLES.items()
    }


    # 8. Create the AI moderator

    moderator_model = model.with_structured_output(
        ModeratorDecision
    )


    # 9. Reusable agent invocation function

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


    # 10. Dynamically create specialist nodes

    def make_node(name: str):

        async def node(state: State):

            print(f"\n[SPEAKER] {name}")

            history = "\n\n".join(
                state["discussion"]
            )

            prompt = f"""
            Original user task:
            {state["task"]}

            Group discussion so far:
            {history or "No previous discussion."}

            Moderator's instruction:
            {state["instruction"]}

            Respond from your specialist perspective.

            Build upon previous contributions.

            Challenge or refine relevant findings.

            Add meaningful information to the discussion.
            """

            text = await ask(name, prompt)

            return {
                "discussion": [
                    f"{name}: {text}"
                ],

                "completed": [name],

                "turns": state["turns"] + 1
            }

        return node


    # 11. Intelligent moderator node

    async def moderator(
        state: State
    ) -> Command[Speaker]:

        print("\n[MODERATOR] Evaluating discussion")


        # Enforce maximum discussion turns

        if state["turns"] >= MAX_TURNS:

            return Command(
                update={
                    "instruction": (
                        "Summarize the available discussion "
                        "and identify unresolved issues."
                    ),

                    "stop_reason": "Maximum turns reached."
                },

                goto="report"
            )


        history = "\n\n".join(
            state["discussion"]
        )


        system_prompt = """
        You are an intelligent moderator responsible
        for managing an expert group discussion.

        Your responsibilities:

        1. Select the most appropriate next speaker.

        2. Provide a specific instruction explaining
           what the selected agent should discuss.

        3. Identify missing perspectives,
           disagreements and unsupported conclusions.

        4. Select previous speakers again when
           clarification or refinement is necessary.

        5. Do not follow a fixed rotation.

        6. Avoid unnecessary repetition.

        7. Select the report agent when the discussion
           sufficiently addresses the original task.

        8. At least one specialist must contribute
           before selecting the report agent.
        """


        user_prompt = f"""
        Original user task:
        {state["task"]}

        Available agents:
        {ROLES}

        Group discussion:
        {history or "Discussion has not started."}

        Previous speakers:
        {state["completed"]}

        Completed specialist turns:
        {state["turns"]} / {MAX_TURNS}

        Evaluate the discussion and determine
        the most appropriate next action.
        """


        decision = await moderator_model.ainvoke([
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ])


        next_agent = decision.next_agent
        instruction = decision.instruction
        reason = decision.reason


        # Prevent premature termination

        if next_agent == "report" and state["turns"] == 0:

            next_agent = "market"

            instruction = (
                "Begin the discussion by analysing "
                "market demand and opportunities."
            )

            reason = "At least one specialist must contribute."


        print(f"[MODERATOR] Next speaker: {next_agent}")
        print(f"[MODERATOR] Reason: {reason}")


        # Finish the group discussion

        if next_agent == "report":

            return Command(
                update={
                    "instruction": instruction,

                    "stop_reason": reason
                },

                goto="report"
            )


        # Select the next speaker

        return Command(
            update={
                "instruction": instruction,

                "discussion": [
                    f"moderator to {next_agent}: "
                    f"{instruction}"
                ]
            },

            goto=next_agent
        )


    # 12. Final report node

    async def report_node(state: State):

        print("\n[REPORT] Generating final report")

        history = "\n\n".join(
            state["discussion"]
        )

        prompt = f"""
        Original user task:
        {state["task"]}

        Complete group discussion:
        {history}

        Moderator's final instruction:
        {state["instruction"]}

        Reason discussion ended:
        {state["stop_reason"]}

        Generate a balanced final business report.

        Consolidate the agreed findings.

        Address financial performance,
        market opportunities, business risks
        and environmental concerns.

        Acknowledge disagreements and uncertainties.

        Clearly identify any perspectives
        that remain insufficiently analysed.

        Do not invent missing information.
        """

        text = await ask("report", prompt)

        return {
            "report": text
        }


    # 13. Construct the graph

    builder = StateGraph(State)

    builder.add_node(
        "moderator",
        moderator
    )

    builder.add_node(
        "report",
        report_node
    )


    # 14. Register specialist nodes

    for name in SPECIALISTS:

        builder.add_node(
            name,
            make_node(name)
        )

        # Every specialist returns to the moderator

        builder.add_edge(
            name,
            "moderator"
        )


    # 15. Define entry and exit points

    builder.add_edge(
        START,
        "moderator"
    )

    builder.add_edge(
        "report",
        END
    )


    # 16. Compile the graph

    graph = builder.compile()


    # 17. Initialize shared state

    initial: State = {
        "task": TASK,

        "discussion": [],

        "completed": [],

        "instruction": "",

        "turns": 0,

        "stop_reason": "",

        "report": ""
    }


    # 18. Execute the group chat

    print("\nGROUP CHAT STARTED")

    async for update in graph.astream(
        initial,
        config={"recursion_limit": 30},
        stream_mode="updates"
    ):

        for name, result in update.items():

            print("\n" + "=" * 60)
            print(f"NODE: {name.upper()}")
            print("=" * 60)

            if name == "moderator":

                print(
                    "Instruction:",
                    result.get("instruction", "")
                )

                if "stop_reason" in result:

                    print(
                        "Discussion ended:",
                        result["stop_reason"]
                    )

            elif name == "report":

                print("\nFINAL REPORT:\n")

                print(result["report"])

            else:

                print(result["discussion"][-1])

                print(
                    f"\nCompleted turns: "
                    f"{result['turns']}"
                )

    print("\nGROUP CHAT COMPLETED")


if __name__ == "__main__":
    asyncio.run(main())
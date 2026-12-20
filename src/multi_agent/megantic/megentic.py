import asyncio
import os 
import operator
import json


from langchain.agents import create_agent
from langgraph.graph import START , END , StateGraph 
from langgraph.types import Command

from langchain_openai import ChatOpenAI # foundary supported class

from typing import Annotated , TypedDict , Literal
from dotenv import load_dotenv
from pydantic import BaseModel , Field


TASK = """
Analyse Nova Motors and produce a balanced report
covering financial performance, market opportunities,
business risks and environmental concerns.
"""


FACTS = """
Nova Motors is a fictional company.

- Revenue increased by 12%.
- Operating margin is 8%.
- Debt increased by 20%.
- EV demand increased by 9%.
- Emissions disclosure is incomplete.
"""




ROLES = {
    "market": "Analyse market demand and opportunities.",

    "financial": "Analyse revenue, profitability and debt.",

    "risk": "Identify financial and operational risks.",

    "esg": "Analyse environmental and governance concerns.",

    "report": "Generate a balanced final business report."
}


SPECIALISTS = [
    "market",
    "financial",
    "risk",
    "esg"
]

MAX_TURNS = 8
MAX_STALLS = 2
MAX_REPLANS = 2


Worker = Literal[
    "market",
    "financial",
    "risk",
    "esg"
]



# ledger shema need for this type

## task ledger

class TaskLedger(BaseModel):

    known_facts: list[str] = Field(
        description="Facts supported by supplied information."
    )

    missing_information: list[str] = Field(
        description="Important information not available."
    )

    plan: list[str] = Field(
        description="Actionable steps for solving the task."
    )


## Progress Ledger 

class ProgressLedger(BaseModel):

    goal_achieved: bool = Field(
        description="Whether the original task is sufficiently addressed."
    )

    making_progress: bool = Field(
        description="Whether the latest worker contribution adds useful progress."
    )

    in_loop: bool = Field(
        description="Whether agents are repeating work without improvement."
    )

    next_agent: Worker

    instruction: str = Field(
        description="Specific task for the next selected specialist."
    )

    reason: str = Field(
        description="Justification of the progress assessment and next action."
    )



class State(TypedDict):

    task: str

    facts: str

    task_ledger: dict

    progress_ledger: dict

    history: Annotated[list[str], operator.add]

    plan_history: Annotated[list[dict], operator.add]

    instruction: str

    turns: int

    stalls: int

    replans: int

    evaluated_turn: int

    status: Literal[
        "running",
        "completed",
        "incomplete"
    ]

    stop_reason: str

    report: str



async def main():

    load_dotenv()

    model = ChatOpenAI(
        model="",
        temperature= 0.5,
        timeout=60,
        max_retries=2
    )


    planner_model = model.with_structured_output(
        TaskLedger
    )

    manager_model = model.with_structured_output(
        ProgressLedger
    )


    agents = {
        name : create_agent(
            model=model,
            system_prompt=f"""
            You are the {name} agent.

            Responsibility:
            {role}

            Use only supplied company facts.

            Previous findings are interpretations,
            not independently verified evidence.

            Do not invent missing information.

            Acknowledge uncertainty and limitations.

            Avoid unnecessary repetition.
            """           
        ) 
        for name , role in ROLES.items()
    }

    async def ask(name: str , prompt: str):

        result = await agents[name].ainvoke({
                        "message" : [
                            {
                                "role" : "user",
                                "content" : prompt
                            }
                        ]
        }

        )


#   outer loop 
    async def planner_node(state: State):

        is_replan = bool(state["task_ledger"])

        print(
            "\n[PLANNER] "
            + ("Revising plan" if is_replan
               else "Creating initial plan")
        )

        system_prompt = """
        You are a Magentic planning manager.

        Create a practical plan using the available
        specialist agents.

        Separate known facts from missing information.

        If a previous plan exists, identify why it
        failed to produce progress and revise it.

        Preserve useful existing findings.

        Do not request unavailable external data.
        Instead, plan around the limitations.

        Your plan must address the original task.
        """

        user_prompt = f"""
        Original task:
        {state["task"]}

        Authoritative company facts:
        {state["facts"]}

        Available specialists:
        {ROLES}

        Previous task ledger:
        {json.dumps(state["task_ledger"], indent=2)}

        Latest progress evaluation:
        {json.dumps(state["progress_ledger"], indent=2)}

        Previous agent findings:
        {chr(10).join(state["history"])}

        Create or revise the task ledger.
        """

        ledger = await planner_model.ainvoke([
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ])

        task_ledger = ledger.model_dump()

        return {
            "task_ledger": task_ledger,

            "plan_history": [task_ledger],

            "stalls": 0,

            "replans": (
                state["replans"] + int(is_replan)
            )
        }


    

        



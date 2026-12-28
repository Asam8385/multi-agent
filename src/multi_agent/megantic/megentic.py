import asyncio
import os 
import operator
import json


from langchain.agents import create_agent
from langgraph.graph import START , END , StateGraph 
from langgraph.types import Command

from langchain_openai import ChatOpenAI # foundary supported class
from langchain_core.messages import AIMessage , HumanMessage , SystemMessage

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
        model="dummy",
        api_key="dummy",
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



    async def manager_node(
            state: State
    ) -> Command[Literal["market" , "financial" , "risk" , "esg" , "planner" , "report"]]:

        system_prompt = """
        You are a Magentic progress manager.
        Judge whether the task is achieved, whether the latest work made
        progress and whether the agents are looping.
        Then pick the next specialist and give a specific instruction.
        """

        user_prompt = f"""
        Original task: {state["task"]}
        Company facts: {state["facts"]}
        Task ledger: {json.dumps(state["task_ledger"], indent=2)}
        Specialists: {SPECIALISTS}
        Findings so far:
        {chr(10).join(state["history"]) or "None"}
        """

        ledger = manager_model.ainvoke(
            [
                SystemMessage , HumanMessage
            ]
        )

        turns = state["turns"]

        stalls = state["stalls"]

        if turns > state["evaluated_turn"] : 
            if ledger.in_loop or not ledger.making_progress :
                stalls +=1
            else:
                stalls = 0


        update = {
            "progress_ledger": ledger.model_dump(),
            "instruction": ledger.instruction,
            "stalls": stalls,
            "evaluated_turn": turns,           
        }

        if ledger.goal_achieved and turns > 0:
            update.update(status="completed", stop_reason="Goal achieved")
            goto = "report"
        elif turns >= MAX_TURNS:
            update.update(status="incomplete", stop_reason="Turn limit reached")
            goto = "report"
        elif stalls >= MAX_STALLS:
            if state["replans"] < MAX_REPLANS:
                goto = "planner"
            else:
                update.update(status="incomplete", stop_reason="Replan limit reached")
                goto = "report"
        else:
            goto = ledger.next_agent


        return Command(update=update , goto=goto)



    def make_specialist(name: str):

        async def node(state: State):
            print(f"\n[{name.upper()}] {state['instruction']}")
            text = await ask(
                name,
                f"""
                Original task: {state["task"]}
                Company facts: {state["facts"]}
                Previous findings:
                {chr(10).join(state["history"]) or "None"}
                Your instruction: {state["instruction"]}
                """,
            )
            return {"history": [f"{name}: {text}"], "turns": state["turns"] + 1}

        return node


    async def report_node(state: State):
        print("\n[REPORT] Writing final report")
        report = await ask(
            "report",
            f"""
            Original task: {state["task"]}
            Company facts: {state["facts"]}
            Status: {state["status"]} ({state["stop_reason"]})
            Findings:
            {chr(10).join(state["history"])}

            Write the report. If the status is incomplete, state what is missing.
            """,
        )
        return {"report": report}



    builder = StateGraph(State)
    builder.add_node("planner", planner_node)
    builder.add_node("manager", manager_node)
    builder.add_node("report", report_node)

    for name in SPECIALISTS:
        builder.add_node(name, make_specialist(name))
        builder.add_edge(name, "manager")

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "manager")
    builder.add_edge("report", END)

    graph = builder.compile()


    print(graph.get_graph().draw_ascii())


    initial: State = {
        "task": TASK,
        "facts": FACTS,
        "task_ledger": {},
        "progress_ledger": {},
        "history": [],
        "plan_history": [],
        "instruction": "",
        "turns": 0,
        "stalls": 0,
        "replans": 0,
        "evaluated_turn": 0,
        "status": "running",
        "stop_reason": "",
        "report": "",
    }

    # result = await graph.ainvoke(initial, config={"recursion_limit": 50})

    # print("\n" + "=" * 50)
    # print(f"Status: {result['status']} ({result['stop_reason']})")
    # print("=" * 50)
    # print(result["report"])


if __name__ == "__main__":
    asyncio.run(main())





        




    


    


    


             











    


    

        



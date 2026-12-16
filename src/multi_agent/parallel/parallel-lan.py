import asyncio
import os
import time
import operator

from typing import Annotated, TypedDict

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, START, END

from src.multi_agent.parallel.config import TASK, ROLES, GUARDRAILS, SPECIALISTS


# 1. Define the shared state

class State(TypedDict):

    task: str

    findings: Annotated[list[str], operator.add]

    completed: Annotated[list[str], operator.add]

    report: str


async def main():

    load_dotenv()

    started = time.perf_counter()

    # 2. Configure the model

    model = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        temperature=0,
        timeout=60,
        max_retries=2
    )

    # 3. Create all specialised agents

    agents = {
        name: create_agent(
            model=model,
            system_prompt=role + GUARDRAILS
        )
        for name, role in ROLES.items()
    }

    # 4. Reusable agent invocation function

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

    def make_node(name: str):

        async def node(state: State):

               elapsed = time.perf_counter() - started

               print(
                  f"[STARTED] {name}: "
                  f"{elapsed:.2f}s"
               )

               # Each specialist receives the original task

               text = await ask(
                  name,
                  state["task"]
               )

               elapsed = time.perf_counter() - started

               print(
                  f"[COMPLETED] {name}: "
                  f"{elapsed:.2f}s"
               )

               return {
                  "findings": [
                     f"{name}: {text}"
                  ],
                  "completed": [name]
               }

        return node

    async def report_node(state: State):

        print("\n[REPORT] All specialists completed")

        combined = "\n\n".join(
            state["findings"]
        )

        prompt = f"""
        Original task:
        {state["task"]}

        Specialist findings:
        {combined}

        Produce the final consolidated report.
        """

        text = await ask("report", prompt)

        return {
            "report": text,
            "completed": ["report"]
        }



    builder = StateGraph(State)

    for name in SPECIALISTS:

         builder.add_node(name , make_node(name))


    builder.add_node("report" , report_node) 


        # 9. Fan-out: schedule all specialists

    for name in SPECIALISTS:

        builder.add_edge(
            START,
            name
        )

    # 10. Fan-in: wait for all specialists

    builder.add_edge(
        SPECIALISTS,
        "report"
    )  # only many to one relationship not viseversa


    # 11. Terminate after report generation

    builder.add_edge(
        "report",
        END
    )

    # 12. Compile the graph

    graph = builder.compile()

    # 13. Initialise shared state

    initial: State = {
        "task": TASK,
        "findings": [],
        "completed": [],
        "report": ""
    }

    print("\nConcurrent workflow started\n")

    # 14. Execute and monitor the graph

    async for update in graph.astream(
        initial,
        stream_mode="updates"
    ):

        for name, result in update.items():

            print("\n" + "=" * 60)
            print(f"AGENT: {name.upper()}")
            print("=" * 60)

            if name == "report":

                print(result["report"])

            else:

                print(result["findings"][0])

    elapsed = time.perf_counter() - started

    print(f"\nTotal execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())


    


    
               
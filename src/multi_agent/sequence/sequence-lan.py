import asyncio
import os 
import operator

from typing import TypedDict , Annotated
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI



from langgraph.graph import START , END , StateGraph

from src.multi_agent.sequence.config import ROLES , TASK , GUARDRAILS

class State(TypedDict):

   task : str
   findings: Annotated[list[str], operator.add]
   completed: Annotated[list[str] , operator.add]
   report : str


async def main():


   load_dotenv()

   model = ChatOpenAI(
      model = "gpt-4.1-mini",
      temperature=0.5,
      timeout=60,
      api_key="dummy",
      max_retries=2
   )

   agents = {
      name : create_agent(
         model= model,
         system_prompt = role + GUARDRAILS
      )
      
         for name , role in ROLES.items()
   }


   async def ask(name: str , state: State ) -> str:

      previous_findings = "\n\n".join(
         state["findings"]
      )

      prompt = f"""

      Original_task : {state["task"]}
      previous_agent findings:
      {previous_findings or "No previous findings"}

      Complete your assigned responsibility   
      """

      response = await agents[name].ainvoke(
         {
            "messages" : [
               {
                  "role" : "user" ,
                  "content" : prompt
               }
            ]
         }
      )


      return str(
         response["message"][-1].content
      )


   def make_node(name: str):

      async def node(state: State):

         print(f"\n[Started] {name}")

         text = await ask(name, state)

         print(f"\n[Completed] {name}")

         if name == "report":

            return {
               "report" : text ,
               "completed" : [name]

            }

         return {
            "findings" : [
               f"{name} : {text}"
            ],
            "completed" : [name]
         }

      return node


   builder = StateGraph(State)

   for name in ROLES:

      builder.add_node(name , make_node(name))

   builder.add_edge(START , "research")
   builder.add_edge("research" , "risk")
   builder.add_edge("risk" , "review")
   builder.add_edge("review" , "report")
   builder.add_edge("report" , END)

   graph = builder.compile()

   initial: State = {
      "task" : TASK , 
      "findings" : [] ,
      "completed" : [],
      "report" : ""
   }

   print(graph.get_graph().draw_ascii())

   with open("text.txt" , "w+") as file:
      file.write(graph.get_graph().draw_ascii())

   print("\n\nWorkflow completed.")

   # async for update in graph.astream(
   #    initial,
   #    stream_mode = ""
   # ): 

   #      for node_name, result in update.items():

   #          print(f"\n{'=' * 50}")
   #          print(f"AGENT: {node_name.upper()}")
   #          print("=" * 50)

   #          if node_name == "report":

   #              print(result["report"])

   #          else:

   #              print(result["findings"][0])

   # print("\nWorkflow completed.")


if __name__ == "__main__":
   asyncio.run(main())
   




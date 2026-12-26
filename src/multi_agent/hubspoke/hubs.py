from __future__ import annotations

import asyncio
import json
import logging
import uuid
import os 
from dotenv import load_dotenv

from typing import Annotated , Literal , TypedDict
import operator

from langchain_core.messages import SystemMessage , AIMessage , HumanMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import START , END , StateGraph 
from langgraph.types import Send

from pydantic import BaseModel , Field


logger = logging.getLogger(__name__)


AgentName = Literal["market", "finance", "risk", "esg"]

ROLES: dict[AgentName, str] = {

    "market": "Assess demand, competition and growth opportunities.",
    "finance": "Assess revenue, margins, debt and financial trade-offs.",
    "risk": "Assess strategic, financial and operational risks.",
    "esg": "Assess sustainability, governance and disclosure gaps.",

}
MAX_ROUNDS = 3
MAX_CONCURRENT_CALLS = 3
QUEUE_TIMEOUT = 10
CALL_TIMEOUT = 30
WORKFLOW_TIMEOUT = 180
MAX_INPUT_CHARS = 20_000
TASK = "Assess Nova Motors and recommend strategic priorities."
CONTEXT = (

    "Fictional example: revenue grew 12%; operating margin is 8%; debt rose 20%; "
    "EV demand grew 9%; emissions disclosure is incomplete."

)

class Finding(TypedDict):
   agent : AgentName
   round : int 
   status : Literal["ok" , "error"]
   content: str




class GraphState(TypedDict, total=False):
    run_id: str
    task: str
    context: str
    round: int
    findings: Annotated[list[Finding], operator.add]  # Parallel writes append.
    decision: Literal["delegate", "finish"]
    selected: list[AgentName]
    instructions: str
    hub_note: str
    report: str
    status: Literal["ok", "partial", "failed"]



class WorkerInput(TypedDict):
    run_id: str
    agent: AgentName
    task: str
    context: str
    instructions: str
    round: int
    findings: list[Finding]




class HubDecision(BaseModel):
    action: Literal["delegate", "finish"]
    agents: list[AgentName] = Field(description="Selected specialists; empty when finishing.")
    instructions: str = Field(description="Focused assignment; empty when finishing.")



class ModelBusyError(TimeoutError):
    pass



class HubandSpoke:
    def __init__(self):
        self.slot = asyncio.Semaphore(MAX_CONCURRENT_CALLS)
        self.model = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            timeout=CALL_TIMEOUT,
            max_retries=0,
            max_tokens=1200,
            cache=False,
        )

        self.router =   self.model.with_structured_output(
            HubDecision , method="json_schema" , strict=True
        )

        self.graph = self.build_graph()


    async def invoke(self , runnable , system_msg : str , data : dict ) :

        try:
            async with asyncio.timeout(CALL_TIMEOUT):

                await self.slot.acquire()
        except TimeoutError as exe:
            raise ModelBusyError("model is busy right now") from exe

        try:
            async with asyncio.timeout(CALL_TIMEOUT):
                await runnable.ainvoke([
                    SystemMessage(content=system_msg), 
                    HumanMessage(content=json.dumps(data , ensure_ascii=True))
                ])
        finally:
             self.slot.release()


    

                
                




    
   



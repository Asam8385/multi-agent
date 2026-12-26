import os 
from dotenv import load_dotenv

from typing import Annotated , Literal
import operator

from langchain_core.messages import SystemMessage , AIMessage , HumanMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import START , END , StateGraph 
from langgraph.types import Send



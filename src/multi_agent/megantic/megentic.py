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



import os
from dotenv import load_dotenv
load_dotenv()

from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, Command

# Import your core global data ledger
from src.core.state import FinancialOrchestrationState
# Import all your verified specialist agent nodes
from src.agents.market_analysis import market_analysis_node
from src.agents.news_synthesizer import news_synthesizer_node
from src.agents.portfolio_analysis import portfolio_analysis_node
from src.agents.final_aggregator import final_aggregator_node
from src.workflow.supervisor_node import supervisor_node
from src.workflow.waiting_room_node import waiting_room_node
from src.agents.goal_planning_worker import goal_planning_worker
from src.agents.finance_qa import finance_qa_node
from langgraph.checkpoint.memory import MemorySaver





# ===================================================
# 🏗️ 4. GRAPH ASSEMBLY & COMPILATION
# ===================================================
# Initialize the blueprint mapping it to our Core Global State Contract
builder = StateGraph(FinancialOrchestrationState)

# Register all graph nodes
builder.add_node("supervisor", supervisor_node)
builder.add_node("MarketAnalysis", market_analysis_node)
builder.add_node("NewsSynthesizer", news_synthesizer_node)
builder.add_node("PortfolioAnalysis", portfolio_analysis_node)
builder.add_node("FinalAggregator", final_aggregator_node)
builder.add_node("waiting_room", waiting_room_node)
builder.add_node("GoalPlanning", goal_planning_worker)
builder.add_node("FinanceQA", finance_qa_node)

# Wire the graph edges and control vectors
builder.add_edge(START, "supervisor")          # The entry point of a user conversation turn
builder.add_edge("waiting_room", "supervisor")  # Loops control back after a parallel fan-out
builder.add_edge("FinalAggregator", END)       # Terminates the turn and streams back to frontend

# Wire the manual edge from worker completions to the barrier node
# builder.add_edge("MarketAnalysis", "waiting_room")
# builder.add_edge("NewsSynthesizer", "waiting_room")
# builder.add_edge("PortfolioAnalysis", "waiting_room")

# Compile into a runnable state machine
memory_backend = MemorySaver()
app = builder.compile(checkpointer=memory_backend)
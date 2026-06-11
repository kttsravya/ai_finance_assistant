from typing import TypedDict, List, Dict, Any, Annotated
import operator
from langchain_core.messages import BaseMessage
from src.utils.completed_tasks_reducer import update_or_reset_list
from src.utils.completed_tasks_reducer import merge_ticker_payloads



class FinancialOrchestrationState(TypedDict):
    # 1. Core Chat Memory
    messages: Annotated[List[BaseMessage], operator.add]
    
    # 2. Simplified Dynamic Routing Controls (No routing_mode!)
    routing_slip: List[str]        # ◄── This single array handles ALL routing context

    # #3. DYNAMIC WORKER TASK CONTEXT
    # # ==========================================
    # # Written dynamically by the supervisor right before a node fires
    # portfolio_task_instruction: str
    
    # 3. Agent Dedicated Data Slots
    market_analysis_data: Annotated[Dict[str, Any], merge_ticker_payloads]
    portfolio_analysis_data: Dict[str, Any]        
    # news_synthesizer_data: Dict[str, Any] 
    news_synthesizer_data: Annotated[Dict[str, Any], merge_ticker_payloads]
    goal_planning_data: Dict[str, Any]
    tax_education_data: Dict[str, Any]
    finance_qa_data: Dict[str, Any]

    completed_tasks_this_turn: Annotated[List[str], update_or_reset_list]           
    
    # 4. Final Aggregator Output
    final_summary_report: str

# ===================================================
#  2. THE WORKER SANDBOX STATE (The Send Payload Contract)
# ===================================================

# Currently Designed WorkerSandboxState for MarketAnalysisAgent & News Synthesizer Agent
class WorkerSandboxState(TypedDict):
    # 1. Core Chat Memory
    messages: List[BaseMessage] # propagting copy of global messages to worker/agent node
    current_ticker: str | None # parse user input and set ticker by supervisor
    task_instruction: str | None # rephrased dynamic Prompt by supervisor


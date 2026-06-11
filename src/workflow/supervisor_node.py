from src.core.state import FinancialOrchestrationState
from pydantic import BaseModel, Field
from typing import List, Optional
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Send, Command
from langchain_core.messages import AIMessage


# ===================================================
# 📐 2. GOAL PARAMETERS (User Input)
# ===================================================
class GoalParameters(BaseModel):
    target_value: Optional[float] = Field(default=None,description="The final target dollar amount the user wants to save up.")
    time_horizon_years: Optional[int] = Field(default=None,description="The number of years they have to reach the goal.")
    monthly_contribution: Optional[float] = Field(default=None,description="How much money they plan to save each month.")
    expected_rate: Optional[float] = Field(default=None,description="The annual interest/growth rate as a decimal (e.g., 5% becomes 0.05).")

# ===================================================
# 📐 1. STRUCTURED REASONING SCHEMAS (Supervisor Output)
# ===================================================
class TaskAllocation(BaseModel):
    agent_name: Literal["MarketAnalysis", "NewsSynthesizer", "PortfolioAnalysis", "GoalPlanning", "FinanceQA"] = Field(
        description="The name of the target specialist worker agent to activate."
    )
    ticker: Optional[str] = Field(
        default=None,
        description="The stock ticker symbol ONLY if the agent requires it (e.g., 'AAPL' or 'NVDA'). Leave None for general portfolio tasks."
    )
    task_instruction: Optional[str] = Field(
        default=None,
        description="A specialized, natural-language directive passed to agents that require custom guidance (e.g., Portfolio Analysis, FinanceQA)."
    )
    # 🌟 The magic addition: structured parameters specifically for the goal engine
    goal_meta: Optional[GoalParameters] = Field(default=None, description="Populated ONLY when routing to goal_planning.")

class OrchestratorPlan(BaseModel):
    reasoning: str = Field(description="Brief internal chain-of-thought justifying the selected parallel execution track.")
    tasks: List[TaskAllocation] = Field(description="The list of parallel sandboxed worker instances to spawn immediately.")



SUPERVISOR_PROMPT = """
You are the Master Operations Supervisor for a multi-agent financial management and goal-planning engine.
Your mission is to analyze the user's initial query and delegate micro-tasks to specific workers.

CRITICAL INTENT:
1. STRICT USER INTENT ALIGNMENT: Only schedule an agent if the user's prompt explicitly asks for information within that agent's domain. If the user did not ask about a specific domain (e.g., portfolios or savings simulations), DO NOT schedule that agent.
2. PARALLEL DELEGATION: If the user asks a compound question (e.g., a math simulation AND an educational question), you MUST schedule both agents to handle each part of the question independently.

YOUR SPECIALIST SQUAD:
1. 'MarketAnalysis': Fetches live asset multipliers, P/E ratios, and SMA trends. (Requires a 'ticker').
2. 'NewsSynthesizer': Fetches live breaking financial press sentiment. (Requires a 'ticker').
3. 'PortfolioAnalysis': Reviews asset thresholds, risks, and client allocation rules. (Requires a 'task_instruction'). Only use if the user explicitly asks about portfolios, risk, or asset allocation guidelines.
4. 'GoalPlanning': Handles goal-planning or savings simulation questions. 
   - When scheduled, your ONLY job is to extract the DELTA parameters explicitly requested or modified in the user's LATEST message and populate the 'goal_meta' object. 
   - Do not guess or invent missing values. If the user only mentions a new rate, only populate the rate.
   - Crucial: Convert percentage strings to decimals (e.g., "7%" or "7" -> 0.07).
5. 'FinanceQA': Handles general, conceptual financial education or terminology definitions (e.g., explaining what bonds are, defining inflation, explaining diversification concepts, or answering "why/how" conceptual questions). 
   - When scheduled, copy the user's conceptual question word-for-word into 'finance_qa_data' under a targeted instruction key.
"""

def supervisor_node(state: FinancialOrchestrationState) -> Command:
    print("\n🧠 [Supervisor] Analyzing conversation history and asset caches...")

    completed_tasks_this_turn = state.get("completed_tasks_this_turn", [])
    
    # Initialize our structured planning model
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(OrchestratorPlan)
    

    # full_system_prompt = SUPERVISOR_PROMPT + cache_status_context
    full_system_prompt = SUPERVISOR_PROMPT

    # 3. Safe message formatting (Defends against accidental tuple leaks)
    sanitized_messages = []
    for msg in state.get("messages", []):
        if hasattr(msg, "content"):
            sanitized_messages.append(msg)
        elif isinstance(msg, (tuple, list)) and len(msg) > 1:
            # Fallback conversion in case a raw tuple slips down the state stream
            sanitized_messages.append(AIMessage(content=str(msg[1])))
        else:
            sanitized_messages.append(AIMessage(content=str(msg)))

    prompt = ChatPromptTemplate.from_messages([
        ("system", full_system_prompt),
        ("placeholder", "{messages}")
    ])
    
    chain = prompt | structured_llm
    plan = chain.invoke({"messages": sanitized_messages})
    
    print(f"🧠 [Supervisor Reasoning]: {plan.reasoning}")
    
    dynamic_goto = []
    newly_spawned_task_names = []
    
    for task in plan.tasks:
        # CIRCUIT BREAKER: Avoid loops by skipping tasks that have already been completed this turn
        if task.agent_name in completed_tasks_this_turn:
            print(f"[Supervisor Guard] Intercepted loop trap. '{task.agent_name}' has already been completed this turn.")
            continue
        
        # if task.agent_name in newly_spawned_task_names:
        #     print(f"[Supervisor Guard] Intercepted loop trap. '{task.agent_name}' has already been spawned this turn.")
        #     continue
        
        newly_spawned_task_names.append(task.agent_name)

        # ticker_token = task.ticker.upper() if task.ticker else "GENERAL"
        
        # # 3. 💾 Fail-Safe Guardrail Checks Using Clean Key Comparisons
        # if task.agent_name == "MarketAnalysis" and market_ticker == ticker_token:
        #     print(f" 💾 [Supervisor Guard] Skipping 'MarketAnalysis' for {ticker_token} (Cache Hit).")
        #     continue
            
        # if task.agent_name == "NewsSynthesizer" and news_ticker == ticker_token:
        #     print(f" 💾 [Supervisor Guard] Skipping 'NewsSynthesizer' for {ticker_token} (Cache Hit).")
        #     continue

        # # 🌟 FIX 2: Guardrail check for portfolio tracking based on active ticker context!
        # if task.agent_name == "PortfolioAnalysis" and portfolio_ticker == ticker_token:
        #     print(f" 💾 [Supervisor Guard] Skipping 'PortfolioAnalysis' for {ticker_token} (Cache Hit).")
        #     continue

        # 🌟 UPDATED: Guardrail check for Goal Planning
        serialized_goal_meta = None
        if task.agent_name == "GoalPlanning":
            # A. Extract what the LLM found in the *current* user turn
            llm_delta = task.goal_meta if hasattr(task, 'goal_meta') else None
            
            # B. Pull the long-term history records directly from the global state channel
            historical_goal_cache = state.get("goal_planning_data") or {}

            # C. Functional helper to safely fall back to history if the current turn didn't modify it
            def resolve_parameter(field_name: str):
                if llm_delta and getattr(llm_delta, field_name, None) is not None:
                    return getattr(llm_delta, field_name)
                return historical_goal_cache.get(field_name)

            # D. Compile a perfectly complete, unified parameter package
            hydrated_goal_params = {
                "target_value": resolve_parameter("target_value"),
                "time_horizon_years": resolve_parameter("time_horizon_years"),
                "monthly_contribution": resolve_parameter("monthly_contribution"),
                "expected_rate": resolve_parameter("expected_rate"),
            }

            # # E. Guardrail Check: If we have data and the user isn't modifying anything, skip the loop!
            # if has_goal_data and not plan.user_is_modifying_or_starting_a_goal:
            #     print(f" 💾 [Supervisor Guard] Skipping 'GoalPlanning' (Cache Hit - No New Modifications).")
            #     continue

            # Assign our perfectly hydrated dictionary straight to the payload structural channel
            serialized_goal_meta = hydrated_goal_params

        # Construct payload container package
        sandbox_payload = {
            "messages": state["messages"],
            "current_ticker": task.ticker.upper() if task.ticker else None,
            "task_instruction": task.task_instruction if task.task_instruction else None,
            "goal_meta": serialized_goal_meta
        }
        
        identifier = f"Ticker: {task.ticker}" if task.ticker else ""
        print(f" └─✈️ Spawning parallel sandbox thread for: '{task.agent_name}' | {identifier}")
        
        dynamic_goto.append(Send(task.agent_name, sandbox_payload))
        
        
    if not dynamic_goto:
        print(" └─🏁 All research loops filled. Forwarding to Final Aggregator node...")
        return Command(
            update={"completed_tasks_this_turn":"__CLEAR__", "routing_slip": []},
            goto="FinalAggregator"
        )
        
    return Command(
        update={"routing_slip": ["waiting_room"], "completed_tasks_this_turn": newly_spawned_task_names},
        goto=dynamic_goto
    )
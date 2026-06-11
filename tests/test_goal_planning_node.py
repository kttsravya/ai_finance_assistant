import operator
from typing import List, Optional, Dict, Any, Annotated
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send
from src.agents.goal_planning_worker import goal_planning_worker
from dotenv import load_dotenv

# Load environment variables (API keys)
load_dotenv()


# ==========================================================
# TURN 1: User says: "I want to save $100k in 5 years with 5% rate"
# ==========================================================
turn_1_messages = [
    HumanMessage(content="I want to save $100k in 5 years, contributing $1000/mo at a 5% rate.")
]

# # Simulate the state passed to the supervisor
state_turn_1 = {
    "messages": turn_1_messages,
    "goal_planning_data": {} # Start clean
}



# 1. Test Supervisor Output for Turn 1
# The supervisor should see goal_cached = "EMPTY"
# It should extract: target_value=100000, time_horizon_years=5, expected_rate=0.05, monthly_contribution=1000

# 2. Simulate Worker Processing Turn 1 Payload
# Imagine the supervisor sends this payload:
sandbox_payload_1 = {
    "goal_meta": {"target_value": 100000.0, "time_horizon_years": 5, "expected_rate": 0.05, "monthly_contribution": 1000.0}
}
# The worker merges it with {} (empty history) and saves it to state
global_goal_cache_after_turn_1 = goal_planning_worker(sandbox_payload_1)
print(global_goal_cache_after_turn_1.update["goal_planning_data"])




# ==========================================================
# TURN 2: User says: "Actually, change the interest rate to 7%"
# ==========================================================
# turn_2_messages = turn_1_messages + [
#     BaseMessage(content="Actually, change the interest rate to 7%")
# ]

# state_turn_2 = {
#     "messages": turn_2_messages,
#     "goal_planning_data": global_goal_cache_after_turn_1 # Contains previous data
# }

# 1. Test Supervisor Output for Turn 2
# Because 'rate' or '%' is in the last message, 'is_new_goal_query' evaluates to True.
# This forces goal_cached = "EMPTY", letting the supervisor evaluate the task!
# The LLM will only find the rate change, so it outputs:
# goal_meta: {"target_value": None, "time_horizon_years": None, "expected_rate": 0.07, "monthly_contribution": None}

# 2. Simulate Worker Processing Turn 2 Payload
sandbox_payload_2 = {
    "goal_meta": {"target_value": None, "time_horizon_years": None, "expected_rate": 0.07, "monthly_contribution": None},
    "goal_planning_data": global_goal_cache_after_turn_1 # We simulate passing history into the worker context
}

# Run the worker to observe the merge
#final_result = goal_planning_worker(sandbox_payload_2)
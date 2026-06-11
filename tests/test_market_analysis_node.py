from dotenv import load_dotenv

load_dotenv() # Load environment variables from .env

# test_node.py
import os
from src.agents.market_analysis import market_analysis_node
from src.core.state import WorkerSandboxState

# Simulate what your LangGraph Supervisor state looks like when it initializes a task
mock_sandbox_state: WorkerSandboxState = {
        "current_ticker": "DELL",   # ◄── Pass the ticker parameter directly here!
        "task_instruction": None,
        "messages": []
    }

# Fire your node function directly!
result = market_analysis_node(mock_sandbox_state)

# Print the outputs to verify your system contracts match up perfectly
print("\n=== VERIFICATION RESULTS ===")
print("Data Payload Extracted:", result.update["market_analysis_data"])
print("\nLLM Text Result Generated:\n", result.update["messages"][0][1])
print("\nNext Jump Targeted:", result.goto)
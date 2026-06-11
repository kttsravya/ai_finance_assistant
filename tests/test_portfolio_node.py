import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from src.agents.portfolio_analysis import portfolio_analysis_node
from src.core.state import WorkerSandboxState

load_dotenv()

def run_portfolio_unit_tests():
    print("🧪 [UNIT TEST] Starting Portfolio Node Validation Ledger...")
    
    # --- TEST 1: Database Lookup Match ---
    print("\n▶️ Running Test 1: File Database Profile Lookups (user_789)...")
    state_t1: WorkerSandboxState = {
        "current_ticker": "TSLA",
        "task_instruction": "Evaluate asset impact.",
        "messages": []
    }
    # Manually pass the user ID inside the configurable metadata block
    config_t1: RunnableConfig = {
        "configurable": {
            "user_id": "user_789"
        }
    }
    
    res_t1 = portfolio_analysis_node(state_t1, config=config_t1)
    print(f"  📊 Cache Key Generated: {res_t1.update['portfolio_analysis_data']['ticker']}")
    print(f"  📝 Assessment Preview:\n{res_t1.update['portfolio_analysis_data']['portfolio_assessment'][:250]}...\n")

    # --- TEST 2: Custom UI Input Override ---
    print("▶️ Running Test 2: Custom Live UI Form Input Overrides (Guest Mode)...")
    state_t2: WorkerSandboxState = {
        "current_ticker": "GENERAL",
        "task_instruction": "Evaluate custom form data.",
        "messages": []
    }
    
    # Simulate the exact data layout our Streamlit form sends
    mock_ui_portfolio = {
        "risk_tolerance": "Conservative",
        "holdings": [
            "- Cash Account Balance: $500,000",
            "- Stash Savings Account: $50,000"
        ],
        "target_baseline": "100% Cash/Liquidity Focused"
    }
    config_t2: RunnableConfig = {
        "configurable": {
            "user_id": "GUEST_USER",
            "ui_custom_portfolio": mock_ui_portfolio
        }
    }
    
    res_t2 = portfolio_analysis_node(state_t2, config=config_t2)
    print(f"  📝 Assessment Preview (Should focus on extreme Cash/Inflation risk):\n{res_t2.update['portfolio_analysis_data']['portfolio_assessment'][:250]}...")

if __name__ == "__main__":
    run_portfolio_unit_tests()
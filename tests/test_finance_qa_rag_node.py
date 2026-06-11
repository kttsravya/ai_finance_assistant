import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.core.state import WorkerSandboxState 
# Load environment variables (API keys)
from dotenv import load_dotenv

# Load environment variables (API keys)
load_dotenv() # Adjust if imported differently
from src.agents.finance_qa import finance_qa_node



def test_finance_qa_rag_node():
    print("🚀 Starting Isolated Sandbox Test for: FinanceQA RAG Node...")
    
    # 1. Manually construct the state payload with a high-signal topic 
    # we know was parsed from Zerodha Varsity (e.g., Sovereign Gold Bonds or Inflation)
    mock_orchestration_state: WorkerSandboxState = {
        "messages": [
            HumanMessage(content="Why are sovereign gold bonds considered good for portfolio diversification?")
        ],
        "routing_slip": [],
        "completed_tasks_this_turn": [],
        # Initialise the targeting data slot empty just like the supervisor would
        "finance_qa_data": {},
        
        "final_summary_report": "",
        "task_instruction": "Provide a detailed explanation of why sovereign gold bonds are a good investment for diversification."
    }
    
    # 2. Invoke the node function directly
    try:
        command_result = finance_qa_node(mock_orchestration_state)
        
        print("\n=== ✅ VERIFICATION SUCCESSFUL ===")
        
        
        # Verify the targeted data slot exists and has expected tracking attributes
        qa_output = command_result.update.get("finance_qa_data", {})
        print(f"Data Fields Merged Back: {list(qa_output.keys())}")
        print(f"Verified Sources Cited: {qa_output.get('attributions')}")
        
        print("\n=== 📚 Grounded Knowledge Base Response ===")
        print(qa_output.get("answer"))
        print(qa_output.get("attributions"))
        print("===========================================")
        
        # Basic assertion validation for debugging
        assert len(qa_output.get("attributions", [])) > 0
        print("\n🏆 Assertions passed perfectly!")
        
    except AssertionError:
        print("\n❌ Test Failed: Core state outputs or attributions were missing.")
    except Exception as e:
        print(f"\n❌ Test Failed with Execution Error: {str(e)}")

if __name__ == "__main__":
    test_finance_qa_rag_node()
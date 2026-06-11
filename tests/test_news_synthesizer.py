import os
from dotenv import load_dotenv
from src.agents.news_synthesizer import news_synthesizer_node
from src.core.state import WorkerSandboxState

# Load environment variables (API keys)
load_dotenv()

def test_news_sandbox_agent():
    print("🚀 Starting Isolated Sandbox Test for: NewsSynthesizer Node...")
    
    # 1. Manually construct the WorkerSandboxState payload 
    # This perfectly mimics what the Supervisor will send via the Send() primitive!
    mock_sandbox_state: WorkerSandboxState = {
        "current_ticker": "AAPL",             # The target stock we want to scan
        "task_instruction": None,             # Not needed for pure news harvesting
        "messages": []                         # Fresh thread simulation
    }
    
    # 2. Invoke the node function directly
    try:
        command_result = news_synthesizer_node(mock_sandbox_state)
        
        print("\n=== ✅ VERIFICATION SUCCESSFUL ===")
        print(f"Target Destination Routed: {command_result.goto}")
        print(f"Data Fields Merged Back: {list(command_result.update.keys())}")
        
        print("\n=== 📰 LLM Generated News Sentiment ===")
        print(command_result.update["messages"][0][1])
        print("=======================================")
        
    except Exception as e:
        print(f"\n❌ Test Failed with Execution Error: {str(e)}")

if __name__ == "__main__":
    test_news_sandbox_agent()
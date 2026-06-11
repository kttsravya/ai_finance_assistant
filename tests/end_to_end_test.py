from dotenv import load_dotenv
load_dotenv() # Load environment variables from .env

from langchain_core.messages import HumanMessage
from src.workflow.graph import app  # Assuming your compiled graph is imported

def run_integration_workflow():
    print("🎬 Initializing Complete Financial Multi-Agent Graph Test Loop...\n")
    
    # 🌟 CONFIGURATION: Keep the thread_id identical across both turns to preserve state memory!
    config = {
        "configurable": {
            "thread_id": "integration_test_session_002",
            "user_id": "user_789"
        }
    }
    
    # =========================================================================
    # 🔄 TURN 1: Setup a completely fresh Goal Planning simulation
    # =========================================================================
    user_query_1 = "I want to save $100k in 5 years, contributing $1000/mo at a 5% rate. Why are sovereign gold bonds considered good for portfolio diversification?"
    #print(f"\n[Turn 1] User: {user_query_1}")

    # user_query_1 = "News of apple and Google"
    print(f"\n[Turn 1] User: {user_query_1}")
    
    initial_state = {
        "messages": [HumanMessage(content=user_query_1)],
        "routing_slip": [],
        "market_analysis_data": {},
        "news_synthesizer_data": {},
        "portfolio_analysis_data": {},
        "goal_planning_data": {},  # Initialize empty container
        "final_summary_report": ""
    }
    
    # Run Turn 1 through the compiled graph
    output_turn_1 = app.invoke(initial_state, config=config)
    
    print("\n-------------------------------------------------------")
    print("🎯 TURN 1 COMPLETE - WORKER RESULT SNAPSHOT:")
    print("-------------------------------------------------------")
    # Inspect what the worker cached into the global memory state
    #print("Cached State:", output_turn_1.get("goal_planning_data"))
    print("-------------------------------------------------------")
    print("\nFinal Aggregator Summary output:")
    print(output_turn_1.get("final_summary_report", "No final report field generated."))

    # =========================================================================
    # 🔄 TURN 2: Delta Modification (Testing parameter continuation memory)
    # =========================================================================
    user_query_2 = "Actually, change the interest rate to 7%. And analyze my portfolio diversification"
    # user_query_2 = "Market Analysis for AAAAPL"
    # user_query_2 = "Compare with Nvidea News"
    print(f"\n[Turn 2] User: {user_query_2}")
    
    # For turn 2, we pass the updated message array. 
    # Because we are using the same 'config' thread_id, LangGraph automatically 
    # keeps the existing cache values in memory behind the scenes.
    turn_2_state = {
        "messages": [HumanMessage(content=user_query_2)],
        # "goal_planning_data": output_turn_1.get("goal_planning_data", {}),
        # "completed_tasks_this_turn": output_turn_1.get("completed_tasks_this_turn", [])
    }
    
    output_turn_2 = app.invoke(turn_2_state, config=config)
    
    # print("\n=======================================================")
    # print("🎯 TURN 2 INTEGRATION COMPLETE - FINAL SYSTEM RESPONSE:")
    # print("=======================================================")
    # # This should display the calculation running with $100k, 5 years, $1000/mo, but with 7% interest!
    # #print("Final Merged Cache:", output_turn_2.get("goal_planning_data"))
    # print("\nFinal Aggregator Summary output:")
    print(output_turn_2.get("final_summary_report", "No final report field generated."))
    # print("=======================================================")

if __name__ == "__main__":
    run_integration_workflow()
import operator
from typing import List, Optional, Dict, Any, Annotated
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send
from langchain_core.runnables import RunnableConfig

def goal_planning_worker(state: Dict[str, Any], config: RunnableConfig) -> Command:
    """
    Sub-graph isolated worker sandbox triggered via Send().
    Executes pure deterministic financial annuity projections locally on the CPU.
    Requires no network circuit boundaries or retry guardrails.
    """
    print("\n🎯 [Worker -> Goal Planning] Processing local calculation parameters...")
    
    # We pull directly from config["configurable"]["goal_meta"] sent by Streamlit.
    # We add defensive fallbacks to state just in case an integration test 
    # passes it via the global state channel instead!
    configurable_data = config.get("configurable", {})
    
    # Check config passport first -> check state second -> fallback to empty dict
    goal_meta = configurable_data.get("goal_meta") or state.get("goal_meta") or {}

    final_target = goal_meta.get("target_value")
    final_horizon = goal_meta.get("time_horizon_years")
    final_contrib = goal_meta.get("monthly_contribution")
    raw_rate = goal_meta.get("expected_rate")

    # 2. Guard against processing incomplete or empty data payloads
    missing_fields = []
    if final_target is None: missing_fields.append("target_value")
    if final_horizon is None: missing_fields.append("time_horizon_years")
    if final_contrib is None: missing_fields.append("monthly_contribution")
    if raw_rate is None: missing_fields.append("expected_rate")

    if missing_fields:
        execution_report = f"Cannot execute goal simulation. Missing required data slots: {', '.join(missing_fields)}"
        fallback_active = True
    else:
        fallback_active = False
        
        # 3. 🌟 BUSINESS LAYER DEFENSE: Normalizing the Annual Interest Rate
        # Mandates that if a user passes a whole number like 7 or 8, it scales cleanly down to 0.07 or 0.08
        final_rate = raw_rate / 100.0 if raw_rate >= 1.0 else raw_rate
        print(f"📈 [Goal Planning Engine] Normalized profile: Target=${final_target:,.2f}, Years={final_horizon}, Monthly=${final_contrib:,.2f}, Rate={final_rate*100:.2f}%")

        # 4. Core Financial Math Engine Execution 
        # Future value of an ordinary annuity equation: FV = P * [((1 + r/12)^(n*12) - 1) / (r/12)]
        months = final_horizon * 12
        monthly_rate = final_rate / 12.0
        
        try:
            if monthly_rate > 0:
                future_value = final_contrib * (((1 + monthly_rate)**months - 1) / monthly_rate)
            else:
                future_value = final_contrib * months
                
            shortfall_surplus = future_value - final_target
            status = "ON TRACK" if shortfall_surplus >= 0 else "SHORTFALL"
            
            execution_report = (
                f"Simulation successful. Over {final_horizon} years at an expected {final_rate*100:.1f}% annual compounding rate, "
                f"contributing ${final_contrib:,.2f}/month will yield ${future_value:,.2f}. Target Goal: ${final_target:,.2f}. "
                f"Status: {status} (Net Difference: ${shortfall_surplus:,.2f})."
            )
        except Exception as math_err:
            # Catch exceptional numeric edge cases like overflows safely without throwing a hard graph crash
            print(f"   ❌ [Math Engine Exception] Overflow or calculation boundary broken: {str(math_err)}")
            execution_report = f"Mathematical projection aborted. Input numbers exceeded processing limits."
            fallback_active = True
    
    print(f"✨ [Goal Planning Engine] Run Completed safely.")

    extracted_payload = {
        "target_value": final_target if not fallback_active else None,
        "time_horizon_years": final_horizon if not fallback_active else None,
        "monthly_contribution": final_contrib if not fallback_active else None,
        "expected_rate": raw_rate if not fallback_active else None,
        "worker_result_summary": execution_report,
        "fallback_active": fallback_active,
        "circuit_tripped": False  # Always False since this is a local CPU node
    }

    # 5. UI message routing mapping
    if fallback_active:
        ui_message = f"⚠️ **Goal Simulation Notice**\n{execution_report}"
    else:
        ui_message = f"🎯 **Goal Savings Simulation Brief**\n{execution_report}"

    # Return updates back up to the parent graph's central state channel
    return Command(
        update={
            "goal_planning_data": extracted_payload,
            "messages": [("assistant", ui_message)]
        },
        goto="waiting_room"
    )
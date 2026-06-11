from src.core.state import FinancialOrchestrationState
from langgraph.types import Command
# ===================================================
# 🚦 3. THE BARRIER WAITING ROOM NODE (Join Sync Point)
# ===================================================
def waiting_room_node(state: FinancialOrchestrationState) -> str:
    """
    The Barrier Sync Node (Waiting Room).
    Acts as the parallel junction box. Once all parallel sandbox workers finish execution,
    they all land here. This function returns control straight back to the Supervisor
    to assess the consolidated data ledger.
    """
    print("🚦 [Waiting Room Barrier] All parallel sandbox execution threads unified. Returning token to Supervisor.")
    return Command(
        goto="supervisor"
    )

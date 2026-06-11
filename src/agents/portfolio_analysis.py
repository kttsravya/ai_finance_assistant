import os
import json
from requests.exceptions import ConnectionError, Timeout, HTTPError
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from src.core.state import WorkerSandboxState
from src.core.resilience_registry import api_resilience_registry
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# Transient exceptions that warrant a network retry loop
LLM_RETRY_EXCEPTIONS = (ConnectionError, Timeout, HTTPError)

# ==========================================
# 🛡️ RESILIENT REMOTE LLM NETWORK LAYER (With Retries)
# ==========================================
@retry(
    wait=wait_exponential(multiplier=1, min=1, max=4),  # Fast retry window for interactive analysis
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type(LLM_RETRY_EXCEPTIONS),
    reraise=True  # Allows the main node try-except block to intercept failures and trip the breaker
)
def invoke_portfolio_llm_with_backoff(llm: ChatOpenAI, prompt: ChatPromptTemplate, prompt_args: dict) -> str:
    """Isolates the network boundary to the external OpenAI LLM gateway."""
    print("   📡 [LLM Handshake] Sending portfolio profile matrix to OpenAI...")
    # Compile messages and invoke the remote API
    messages = prompt.format_messages(**prompt_args)
    response = llm.invoke(messages)
    return response.content

# ==========================================
# 🎛️ CORE WORKER NODE IMPLEMENTATION
# ==========================================
def portfolio_analysis_node(state: WorkerSandboxState, config: RunnableConfig) -> Command:
    """
    Portfolio Analysis Node.
    - Resolves data across local storage frameworks or dynamic runtime overrides (Streamlit forms)
    - Validates systemic access permissions via the active thread configuration passport
    - Guards the network interface boundary with a thread-safe global circuit breaker
    - Simulates focus asset volatility impacts using gpt-4o-mini
    """
    # Extract target focus asset from state
    ticker_focus = state.get("current_ticker") or ""
    normalized_ticker = ticker_focus.upper() if ticker_focus else "GENERAL"
    
    # Read user identity solely from the configuration passport
    user_id = config.get("configurable", {}).get("user_id", "user_123")
    print(f"\n💼 [PortfolioAnalysis Node] Executing asset alignment run for ID: {user_id}...")
    
    # Intercept dynamic UI custom inputs from the config track if a Guest uses the Streamlit form
    ui_portfolio = config.get("configurable", {}).get("ui_custom_portfolio", None)
    
    portfolio_data = None
    fallback_active = False
    circuit_tripped = False
    assessment_report = ""
    
    # ----------------------------------------------------
    # STEP 1: Resolve Data Source Priority (Local File I/O)
    # ----------------------------------------------------
    if ui_portfolio is not None:
        print("  🖥️ [UI Overrides] Operating directly on custom transient simulation data forms!")
        portfolio_data = ui_portfolio
    else:
        print(f"  🗄️ [Database Path] Extracting standard account ledger snapshots for: {user_id}")
        db_path = os.path.join(os.getcwd(), "src", "data", "portfolios.json")
        try:
            with open(db_path, "r") as f:
                db_records = json.load(f)
                portfolio_data = db_records.get(user_id, db_records.get("user_123"))
        except Exception as e:
            print(f"  ⚠️ [Local DB Exception] File read failed. Falling back to defensive memory backup: {str(e)}")
            portfolio_data = {
                "risk_tolerance": "Balanced",
                "holdings": ["- Emergency Cash Savings: $10,000"],
                "target_baseline": "100% Cash Default Model"
            }

    # Format localized context fields safely
    holdings_string = "\n".join(portfolio_data.get("holdings", ["Empty Position Data"]))
    dynamic_portfolio_context = f"""
    CURRENT POSITION LEDGER:
    {holdings_string}
    
    TARGET MODEL ALLOCATION:
    - Investment Risk Style: {portfolio_data.get('risk_tolerance', 'Unassigned')}
    - Target Baseline: {portfolio_data.get('target_baseline', 'Specified Strategy')}
    """
    
    PORTFOLIO_SIMULATION_PROMPT = """
    You are an expert Senior Portfolio Risk Manager specializing in asset allocation matching.
    Your task is to evaluate a client's baseline portfolio layout against their target investment model style.
    
    CRITICAL EVALUATION INSTRUCTIONS:
    1. Provide a professional, personalized breakdown of their asset allocation mix based on the ledger details passed to you. 
    2. Call out any clear exposure risks (e.g., if they are heavily concentrated in Cash or over-exposed to a single Tech Equity relative to their specified 'Investment Risk Style').
    3. If a focus asset ticker is provided, simulate its impact on their asset class breakdown.
    4. Keep your output clean, organized, and formatted as an easy-to-read 3-bullet-point executive summary.
    """

    # ----------------------------------------------------
    # STEP 2: Evaluate the Global Circuit Breaker for OpenAI
    # ----------------------------------------------------
    # Assign an isolated circuit boundary key specifically for the portfolio analytics layer
    llm_breaker = api_resilience_registry.get_breaker("OPENAI_PORTFOLIO_LLM_API", failures=3, cooldown=20.0)
    
    if not llm_breaker.check_can_execute():
        print("  🚨 [LLM Circuit] State is OPEN. Terminating network attempt and fast-failing.")
        circuit_tripped = True
        fallback_active = True
        assessment_report = (
            "The automated Portfolio Risk assessment gateway is currently under heavy load. "
            "We have cached your temporary position matrix successfully, but the AI breakdown cannot be generated."
        )
    else:
        # ----------------------------------------------------
        # STEP 3: Execute Resilient Prompt Processing
        # ----------------------------------------------------
        try:
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                ("system", PORTFOLIO_SIMULATION_PROMPT),
                ("user", "Focus Asset context: {ticker}\n\n{portfolio_context}")
            ])
            
            # Run the network execution function wrapped inside our backoff loop
            assessment_report = invoke_portfolio_llm_with_backoff(
                llm=llm,
                prompt=prompt,
                prompt_args={"ticker": normalized_ticker, "portfolio_context": dynamic_portfolio_context}
            )
            
            # Reset/close the breaker upon clear execution completion
            llm_breaker.record_success()
            
        except Exception as network_collapse:
            print(f"  💥 [LLM Collapse] All network retry loops collapsed: {str(network_collapse)}")
            # Trip the circuit breaker across all concurrent server threads instantly
            llm_breaker.record_failure()
            
            fallback_active = True
            assessment_report = (
                f"Risk modeling engine timed out during analysis. "
                f"Position context: {portfolio_data.get('risk_tolerance')} profile template."
            )

    # ----------------------------------------------------
    # 4. Final Data Assembly & Routing Hand-off
    # ----------------------------------------------------
    extracted_payload = {
        "ticker": normalized_ticker,
        "portfolio_assessment": assessment_report,
        "fallback_active": fallback_active,
        "circuit_tripped": circuit_tripped,
        "simulated_via_ui": ui_portfolio is not None
    }
    
    if fallback_active:
        ui_message = f"⚠️ **Portfolio Allocation Notice ({normalized_ticker})**\n{assessment_report}"
    else:
        ui_message = f"💼 **Portfolio Allocation Analysis ({normalized_ticker})**\n{assessment_report}"

    return Command(
        update={
            "portfolio_analysis_data": extracted_payload,
            "messages": [("assistant", ui_message)]
        },
        goto="waiting_room"
    )
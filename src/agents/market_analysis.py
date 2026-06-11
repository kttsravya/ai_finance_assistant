import yfinance as yf
from typing import Dict, Any
import threading  # 🌟 NEW IMPORT: Required for thread-safe cache operations
from datetime import datetime, timedelta  # 🌟 NEW IMPORT: Required for checking TTL expiration
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI  
from langgraph.types import Command
from src.core.state import WorkerSandboxState
from src.core.resilience_registry import api_resilience_registry
from requests.exceptions import ConnectionError, Timeout, HTTPError
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# ==========================================
# 💾 GLOBAL HEAP CACHE STORAGE (Process Level)
# ==========================================
# NEW BLOCK: Shared across all parallel agent threads in memory heap.
# Keys will be uppercase tickers (e.g., "AAPL"), values will hold the data and expiration timestamp.
GLOBAL_MARKET_CACHE: Dict[str, Dict[str, Any]] = {}
market_cache_lock = threading.Lock()  # Guarantees safety when parallel threads write/read simultaneously

MARKET_CACHE_TTL_MINUTES = 15  # Volatility threshold: Stock multiples/moving averages change slowly

# ==========================================
# 📋 SYSTEM PROMPT BOUNDARIES (The Scope)
# ==========================================
MARKET_ANALYST_PROMPT = """
You are a conservative Wall Street Research Analyst. 
Your objective is to evaluate a raw financial statistics payload and synthesize a highly structured, factual analysis brief.

EXECUTIVE INSTRUCTIONS:
1. P/E Evaluation: Factual comment on the Valuation (e.g., A trailing P/E above 30 is typically considered a premium/expensive multiplier for large tech assets).
2. Trend Evaluation: Compare the 'current_price' to the 'fifty_day_sma' and 'two_hundred_day_sma'. 
   - If price is above both: The asset is in a clear Technical Bullish Trend.
   - If price is below both: The asset is in a Technical Bearish Trend.
3. Strict Output Constraints: You MUST output exactly two distinct markdown bullet points. Do not write a summary paragraph. Do not add intro or outro fluff.
4. Compliance Guardrail: Do NOT offer financial advice or tell the user to "buy" or "sell". Speak exclusively to historical facts and trend mathematics.
"""

PRODUCTION_RETRY_CONDITIONS = (ConnectionError, Timeout, HTTPError)

@retry(wait=wait_exponential(multiplier=1, min=2, max=10),
stop=stop_after_attempt(3),
retry = retry_if_exception_type(PRODUCTION_RETRY_CONDITIONS),
reraise=True)
def fetch_raw_ticker_data_with_backoff(ticker_symbol: str) -> dict:
    print(f" 📡 [API Handshake] Attempting network request for: {ticker_symbol}...")
    stock = yf.Ticker(ticker_symbol)
    info = stock.info
    
    raw_metrics = {
        "ticker": ticker_symbol,
        "current_price": info.get("currentPrice"),
        "trailing_pe": info.get("trailingPE"),
        "fifty_day_sma": info.get("fiftyDayAverage"),
        "two_hundred_day_sma": info.get("twoHundredDayAverage"),
        "market_cap": info.get("marketCap"),
        "average_volume": info.get("averageVolume")
    }

    if raw_metrics["current_price"] is None:
        raise ValueError(f"Ticker token context '{ticker_symbol}' returned an empty or invalid API payload.")
        
    return raw_metrics


def market_analysis_node(state: WorkerSandboxState) -> Command:
    """
    Market Analysis Node.
    - Resolves data immediately from process heap if a fresh cache hit is detected
    - Checks the Global Circuit Breaker Registry to ensure the Yahoo Stock API is healthy on cache miss
    - Employs an exponential backoff retry loop on external API down-times
    - Uses gpt-4o-mini to interpret boundaries and caches the final generated text summary
    """
    ticker_symbol = state.get("current_ticker", "AAPL").upper().strip()
    now = datetime.now()
    print(f"\n📈 [MarketAnalysis Node] Evaluating circuit and cache boundaries for: {ticker_symbol}...")

    # =========================================================================
    #  NEW ARCHITECTURAL LAYER: THREAD-SAFE PROCESS-LEVEL HEAP CACHE CHECK
    # =========================================================================
    with market_cache_lock:
        if ticker_symbol in GLOBAL_MARKET_CACHE:
            cached_node = GLOBAL_MARKET_CACHE[ticker_symbol]
            # If current time is before the assigned expiration, short-circuit the whole node!
            if now < cached_node["expires_at"]:
                print(f"   ⚡ [Cache HIT] Serving raw metrics and LLM summary from RAM for: {ticker_symbol}")
                
                # Instantly exit the node back up to LangGraph with the completely hydrated data matrix
                return Command(
                    update={
                        "market_analysis_data": cached_node["extracted_payload"],
                        "messages": [("assistant", f"📊 **Market Analysis Brief ({ticker_symbol}) [Cached]**\n{cached_node['extracted_payload']['technical_summary']}")]
                    },
                    goto="waiting_room"
                )

    # =========================================================================
    # CACHE MISS FLOW -> Continue to traditional circuit/network processing
    # =========================================================================
    print(f"   🔄 [Cache MISS] Data missing or expired. Fetching fresh telemetry for: {ticker_symbol}")
    breaker = api_resilience_registry.get_breaker("YAHOO_STOCK_API", failures=2, cooldown=45.0)
    
    raw_metrics = {}
    circuit_tripped = False

    if not breaker.check_can_execute():
        print(f"   🚨 [Circuit Breaker ACTIVE] Fast-failing thread to prevent network blocking.")
        circuit_tripped = True
        raw_metrics = {
            "ticker": ticker_symbol,
            "error": "Market data feeds are temporarily offline due to structural network issues. Circuit breaker active."
        }
    else:
        try:
            raw_metrics = fetch_raw_ticker_data_with_backoff(ticker_symbol)
            breaker.record_success()
            
        except Exception as error:
            print(f"   💥 [Error Recovery] All exponential retries exhausted for '{ticker_symbol}'.")
            breaker.record_failure()
            
            #  NEW RESILIENCE HOOK: If network fails but an expired stale cache element exists, rescue it!
            with market_cache_lock:
                if ticker_symbol in GLOBAL_MARKET_CACHE:
                    print(f"   🛡️ [Rescued Data] Serving expired stale cache asset to prevent system crash.")
                    stale_payload = GLOBAL_MARKET_CACHE[ticker_symbol]["extracted_payload"].copy()
                    stale_payload["technical_summary"] += "\n\n*(Note: Displaying stale fallback data. Live financial streams are currently unreachable)*"
                    
                    return Command(
                        update={
                            "market_analysis_data": stale_payload,
                            "messages": [("assistant", f"⚠️ **Market Analysis Brief ({ticker_symbol}) [Stale Fallback]**\n{stale_payload['technical_summary']}")]
                        },
                        goto="waiting_room"
                    )
            
            raw_metrics = {
                "ticker": ticker_symbol,
                "error": f"Asset verification failed. Data source unavailable or token '{ticker_symbol}' is invalid. Raw error: {str(error)}"
            }

    # Intelligence Model Processing Layer
    if "error" not in raw_metrics:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", MARKET_ANALYST_PROMPT),
            ("human", "Evaluate these metrics for {ticker}: {metrics}")
        ])
        
        chain = prompt | llm
        response = chain.invoke({
            "ticker": ticker_symbol,
            "metrics": str(raw_metrics)
        })
        analysis_brief = response.content
    else:
        analysis_brief = f"Analysis Aborted: {raw_metrics['error']}"
    
    print(f" └─✨ [MarketAnalysis Node] Task complete. Outputting safe payloads to ledger.")

    extracted_payload = {
        "ticker": ticker_symbol,
        "metrics": raw_metrics,
        "technical_summary": analysis_brief,
        "fallback_active": "error" in raw_metrics,
        "circuit_tripped": circuit_tripped
    }
    
    # =========================================================================
    #  NEW ARCHITECTURAL LAYER: POPULATE GLOBAL HEAP ON SUCCESSFUL EXECUTION
    # =========================================================================
    if "error" not in raw_metrics:
        with market_cache_lock:
            GLOBAL_MARKET_CACHE[ticker_symbol] = {
                "extracted_payload": extracted_payload,
                "expires_at": now + timedelta(minutes=MARKET_CACHE_TTL_MINUTES)
            }
            print(f"   💾 [Cache WRITE] Matrix and LLM narrative successfully committed to heap for {ticker_symbol}.")

    if extracted_payload["fallback_active"]:
        ui_message = f"⚠️ **Market Analysis Notice ({ticker_symbol})**\n{analysis_brief}"
    else:
        ui_message = f"📊 **Market Analysis Brief ({ticker_symbol})**\n{analysis_brief}"

    return Command(
        update={
            "market_analysis_data": extracted_payload,
            "messages": [("assistant", ui_message)]
        },
        goto="waiting_room"
    )
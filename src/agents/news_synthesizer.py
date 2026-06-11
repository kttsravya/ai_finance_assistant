import yfinance as yf
from typing import Dict, Any
from requests.exceptions import ConnectionError, Timeout, HTTPError
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from src.core.state import WorkerSandboxState
from src.core.resilience_registry import api_resilience_registry
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

NEWS_ANALYST_PROMPT = """
You are an expert financial journalist and sentiment analyst.
Your objective is to read a collection of media headlines or search results and synthesize a highly concise sentiment summary.

EXECUTIVE INSTRUCTIONS:
1. Summarize Themes: Group the information into 2 key overarching market narratives based on the text.
2. Determine Sentiment: Conclude with a clear statement on whether the immediate short-term news sentiment is Bullish, Bearish, or Neutral.
3. Strict Output Constraints: You MUST output exactly two distinct markdown bullet points summarizing the themes, plus a final bolded sentiment line. Do not write filler introduction text.
4. Compliance Guardrail: Speak exclusively to market positioning. Do not predict stock price movements.
"""

# Transient network issues that justify an exponential retry loop
PRODUCTION_RETRY_CONDITIONS = (ConnectionError, Timeout, HTTPError)


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=6),
    stop=stop_after_attempt(2), # Low max attempts to prevent blocking other parallel nodes too long
    retry=retry_if_exception_type(PRODUCTION_RETRY_CONDITIONS),
    reraise=True
)
def fetch_yfinance_news_with_backoff(ticker_symbol: str) -> list:
    """Isolates and retries the primary yfinance news scraping layer."""
    stock = yf.Ticker(ticker_symbol)
    return stock.news

@retry(
    wait=wait_exponential(multiplier=1, min=2, max=6),
    stop=stop_after_attempt(2),
    retry=retry_if_exception_type(PRODUCTION_RETRY_CONDITIONS),
    reraise=True
)
def fetch_tavily_search_with_backoff(search_tool: TavilySearchResults, query: str) -> list:
    """Isolates and retries the fallback web search tooling engine."""
    return search_tool.invoke({"query": query})


# ==========================================
# 🎛️ CORE WORKER NODE IMPLEMENTATION
# ==========================================
def news_synthesizer_node(state: WorkerSandboxState) -> Command:
    """
    News Synthesizer Node.
    - Isolates ticker targeting from sandbox token paths
    - Evaluates YAHOO_NEWS_API and TAVILY_SEARCH_API global circuit breakers independently
    - Runs isolated network blocks with exponential backoff configurations
    - Falls back to live structural diagnostic logs if both networks are blacked out
    """
    ticker_symbol = state.get("current_ticker", "AAPL").upper()
    print(f"\n📰 [NewsSynthesizer Node] Running resilience checks for: {ticker_symbol}...")

    headlines_payload = ""
    fallback_active = False
    circuit_tripped = False

    # Fetch dedicated circuit boundary tracking variables from the singleton registry
    yfinance_news_breaker = api_resilience_registry.get_breaker("YAHOO_NEWS_API", failures=2, cooldown=30.0)
    tavily_breaker = api_resilience_registry.get_breaker("TAVILY_SEARCH_API", failures=2, cooldown=30.0)

    # ----------------------------------------------------
    # TIER 1: Attempt the Primary yfinance Scraper Feed
    # ----------------------------------------------------
    if not yfinance_news_breaker.check_can_execute():
        print("   🚨 [Yahoo News Circuit] State is OPEN. Skipping primary scraper step.")
        circuit_tripped = True
    else:
        try:
            raw_news_list = fetch_yfinance_news_with_backoff(ticker_symbol)
            
            if raw_news_list and len(raw_news_list) > 0:
                formatted_headlines = []
                for article in raw_news_list[:5]:
                    content_block = article.get("content", {})
                    title = content_block.get("title")
                    provider_info = content_block.get("provider", {})
                    publisher = provider_info.get("displayName") if isinstance(provider_info, dict) else provider_info
                    
                    if title:
                        formatted_headlines.append(f"- {title} (Source: {publisher or 'Unknown'})")
                
                if formatted_headlines:
                    headlines_payload = "\n".join(formatted_headlines)
                    print(f"   ✅ [Yahoo News Circuit] Harvested {len(formatted_headlines)} live headlines.")
                    yfinance_news_breaker.record_success()
                    
        except Exception as e:
            print(f"   💥 [Yahoo News Failure] Retries exhausted or bad data: {str(e)}")
            yfinance_news_breaker.record_failure()

    # ----------------------------------------------------
    # TIER 2: Enterprise Web Search Grounding Fallback
    # ----------------------------------------------------
    if not headlines_payload:
        fallback_active = True
        print("   🔄 [NewsSynthesizer] Primary feed empty or down. Initiating Tier 2 Web Search Fallback...")
        
        if not tavily_breaker.check_can_execute():
            print("   🚨 [Tavily Search Circuit] State is OPEN. Skipping search pipeline.")
            circuit_tripped = True
            headlines_payload = f"Error: All financial news APIs and fallback search engines are currently throttled."
        else:
            try:
                search_tool = TavilySearchResults(max_results=4)
                search_query = f"{ticker_symbol} stock market breaking news financial sentiment 2026"
                
                search_results = fetch_tavily_search_with_backoff(search_tool, search_query)
                
                extracted_snippets = []
                for result in search_results:
                    extracted_snippets.append(f"Content: {result['content']} (Source Link: {result['url']})")
                    
                headlines_payload = "\n\n".join(extracted_snippets)
                print("   📡 [Tavily Search Circuit] Grounding search returned successful results matrix.")
                tavily_breaker.record_success()
                
            except Exception as search_err:
                print(f"   💥 [Tavily Search Failure] Fallback search line collapsed: {str(search_err)}")
                tavily_breaker.record_failure()
                headlines_payload = f"Critical Exception: Media coverage pipelines completely blocked for ticker '{ticker_symbol}'."

    # ----------------------------------------------------
    # 3. Intelligence Model Processing Layer
    # ----------------------------------------------------
    # If both tiers fully failed, headlines_payload carries our "Critical Exception" flag text
    if "Critical Exception" not in headlines_payload and "Error:" not in headlines_payload:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", NEWS_ANALYST_PROMPT),
            ("human", "Synthesize the market sentiment from this current context for {ticker}:\n\n{headlines}")
        ])
        
        chain = prompt | llm
        response = chain.invoke({
            "ticker": ticker_symbol,
            "headlines": headlines_payload
        })
        news_brief = response.content
    else:
        # Avoid wasting money on gpt-4o-mini if there is nothing to read
        news_brief = f"Analysis Aborted: {headlines_payload}"
    
    print(f" └─✨ [NewsSynthesizer Node] Complete. Forwarding payload to waiting room ledger.")

    extracted_payload = {
        "ticker": ticker_symbol,
        "sentiment_summary": news_brief,
        "fallback_active": fallback_active,
        "circuit_tripped": circuit_tripped,
        "payload_source": "tavily_search" if fallback_active and "Analysis Aborted" not in news_brief else "yahoo_news"
    }
    
    # 4. Formulate UI messaging output
    if "Analysis Aborted" in news_brief:
        ui_message = f"⚠️ **News Sentiment Alert ({ticker_symbol})**\n{news_brief}"
    else:
        ui_message = f"📰 **News Sentiment Brief ({ticker_symbol})**\n{news_brief}"

    return Command(
        update={
            "news_synthesizer_data": extracted_payload,
            "messages": [("assistant", ui_message)]
        },
        goto="waiting_room"
    )
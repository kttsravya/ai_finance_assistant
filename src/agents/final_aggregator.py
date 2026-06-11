from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from src.core.state import FinancialOrchestrationState

AGGREGATOR_PROMPT = """
You are the Chief Investment Editor for an elite wealth management application.
Your objective is to read a user's conversation history along with a collection of raw research data provided by specialist backend agents, and synthesize a polished executive brief.

RESOURCES AVAILABLE:
- Market Metrics Data (Live yfinance metrics): {market_data}
- Media Sentiment Data (Scraped streaming narratives): {news_data}
- Portfolio Risk Evaluation (Allocation snapshots): {portfolio_data}
- Goal Planning Data (Annuity CPU math simulations): {goal_planning_data}
- Finance QA Data (Verified Local Knowledge Base Text Book Chunks): {finance_qa_data}

EXECUTIVE DIRECTIVES:
1. Contextual Relevance: Read the conversation history. Address the user's primary intent directly. 

2. Intelligent Omission: If a research data cache is empty or states it was not requested, completely ignore it. Do not tell the user "This data was empty." Simply focus beautifully on the fields that were processed.

3. Strict Source Attribution Boundary: 
   - Stated clearly: ONLY the 'Finance QA Data' resource contains legally verified textual documentation source files (found inside its 'attributions' metadata field).
   - You MUST preserve and print these specific bibliography citations at the bottom of your Finance QA explanation using a bulleted 'Sources & Document Attributions:' list.
   - For all other resources (Market Metrics, Media Sentiment, Portfolio Risk, Goal Planning), you must NEVER generate or invent source citations, footers, or bibliographies. Treat them exclusively as standard analytical facts and figures to be integrated into your narrative body text.

4. Presentation Tone: Maintain an authoritative, institutional, clear investment presentation format. Use clean markdown formatting with professional subheaders.
"""

def final_aggregator_node(state: FinancialOrchestrationState) -> dict:
    print(" [FinalAggregator Node] AI-Synthesizing comprehensive executive report...")
    
    # 1. Initialize our intelligence engine
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2) # Small temperature allows for elegant prose stitching
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", AGGREGATOR_PROMPT),
        ("placeholder", "{messages}") # Injects the entire conversational history thread context automatically
    ])
    
    # 2. Extract our global factual data slots
    chain = prompt | llm
    report_content = chain.invoke({
        "messages": state["messages"],
        "market_data": str(state.get("market_analysis_data", {})),
        "news_data": state.get("news_synthesizer_data", "Not requested."),
        "portfolio_data": state.get("portfolio_analysis_data", "Not requested."),
        "goal_planning_data": state.get("goal_planning_data", "Not requested."),
        # "tax_education_data": state.get("tax_education_data", "Not requested."),
        "finance_qa_data": state.get("finance_qa_data", "Not requested."),
    })
    
    final_report = report_content.content

    # 3. Update the final output fields on the global ledger bus
    return {
        "final_summary_report": final_report,
        "messages": [("assistant", final_report)]
    }
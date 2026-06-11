from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command
from src.core.state import WorkerSandboxState
import os
import os
from typing import Dict, Any
from requests.exceptions import ConnectionError, Timeout, HTTPError
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Command
from src.core.state import WorkerSandboxState
from src.core.resilience_registry import api_resilience_registry
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

FINANCE_QA_SYSTEM_PROMPT = """You are a precise Financial Education Agent. 
Your goal is to answer the user's question using ONLY the verified text snippets below.

EXECUTIVE INSTRUCTIONS FOR CITATIONS:
1. Formulate a direct, comprehensive explanation answering the query.
2. At the absolute bottom of your response, create a dedicated 'SOURCES USED:' markdown section. 
3. List the unique source file names that directly helped you answer the question based on the text segments provided. Do not invent sources that are not in the context list.

VERIFIED KNOWLEDGE BASE SNIPPETS:
{context}"""

# 1. Warm up the database and LLM once when the server initializes
# We use text-embedding-3-small to perfectly match what your ETL script used!
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# Path to the directory your ETL pipeline just successfully created
DB_PATH = "production_faiss_index"

if os.path.exists(DB_PATH):
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    print("💾 [System] Finance QA RAG loaded local FAISS database successfully.")
else:
    vector_db = None
    print("⚠️ [System] Warning: production_faiss_index not found. Fallback mode active.")

# Transient errors thrown by external AI infrastructure networks
LLM_RETRY_EXCEPTIONS = (ConnectionError, Timeout, HTTPError)

# ==========================================
# 🛡️ RESILIENT REMOTE LLM NETWORK LAYER (With Retries)
# ==========================================
@retry(
    wait=wait_exponential(multiplier=1, min=1, max=4),  # Fast retry window for real-time chat QA
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type(LLM_RETRY_EXCEPTIONS),
    reraise=True  # Allows the local node try-catch block to trip the circuit breaker on collapse
)
def invoke_llm_with_backoff(chain, query_args: dict) -> str:
    """Isolates the volatile network boundary to the external OpenAI gateway."""
    print("   📡 [LLM Handshake] Querying OpenAI inference endpoint...")
    response = chain.invoke(query_args)
    return response.content

# Finance QA Agent: Provides educational financial breakdowns with multi-tier resilience

# ==========================================
# 🎛️ CORE WORKER NODE IMPLEMENTATION
# ==========================================
def finance_qa_node(state: WorkerSandboxState) -> Command:
    """
    Finance QA Node.
    - Extracts targeted educational prompt instructions from sandbox scopes
    - Runs bare-metal vector indexing local similarity search across chunk pools
    - Evaluates the OPENAI_QA_LLM_API global cross-thread circuit breaker
    - Safely passes text payloads down to our retry-guarded inference function
    - Controls workflow routing forward safely into the waiting_room join barrier
    """
    print("\n🎯 [Worker -> Finance Q&A RAG] Executing Knowledge Base Lookup...")
    
    # 1. Extract the target question out of the task itinerary instruction
    user_query = state.get("task_instruction", "")
    
    context_str = "No verified data found."
    sources = ["Internal Fallback Engine"]
    fallback_active = False
    circuit_tripped = False
    ai_response_text = ""

    # 2. STEP 1: Local FAISS Retrieval (No Network, No Breaker/Retry Needed)
    if vector_db and user_query:
        try:
            # Retrieve the top 3 most semantically relevant paragraphs purely via CPU memory vector operations
            matching_docs = vector_db.similarity_search(user_query, k=3)
            
            if matching_docs:
                context_str = "\n\n".join([doc.page_content for doc in matching_docs])
                print(f"   ✅ [Local FAISS] Harvested {len(matching_docs)} relevant context fragments.")
                sources = list(set([doc.metadata.get("source", "Unknown Source") for doc in matching_docs]))
        except Exception as local_io_err:
            # Catching hard failures like local dimension or corruption bugs
            print(f"   ❌ [Critical Local Error] FAISS local retrieval failure: {str(local_io_err)}")
            context_str = f"Internal Database Index Error: {str(local_io_err)}"
    
    # updated for source attribution in context
    formatted_context_list=[]
    formatted_context_list.append(f"[SOURCE FILE: {sources}]\n{context_str}\n---")
    context_with_sources = "\n\n".join(formatted_context_list)

    # 3. STEP 2: Evaluate the Global Circuit Breaker for the OpenAI Gateway
    llm_breaker = api_resilience_registry.get_breaker("OPENAI_QA_LLM_API", failures=3, cooldown=20.0)
    
    if not llm_breaker.check_can_execute():
        print("   🚨 [LLM Circuit] State is OPEN. Skipping network call to fast-fail safely.")
        circuit_tripped = True
        fallback_active = True
        ai_response_text = "Our educational AI inference clusters are currently heavily throttled. Please try again in a few moments."
    else:
        # 4. STEP 3: Resilient LLM Prompt Processing Layer
        try:
            llm = ChatOpenAI(model="gpt-4o", temperature=0.2)
            qa_prompt = ChatPromptTemplate.from_messages([
                ("system", FINANCE_QA_SYSTEM_PROMPT),
                ("human", "{question}")
            ])
            qa_chain = qa_prompt | llm
            
            # Fire the network function guarded by tenacity's exponential backoff loop
            ai_response_text = invoke_llm_with_backoff(
                chain=qa_chain, 
                query_args={"context": context_with_sources, "question": user_query}
            )
            
            # If successful, close/reset the global circuit breaker metrics
            llm_breaker.record_success()
            
        except Exception as network_error:
            # Handle scenario where all 3 retries collapsed under network latency or outages
            print(f"   💥 [LLM Failure] All OpenAI exponential retries exhausted: {str(network_error)}")
            llm_breaker.record_failure() # Trip the circuit breaker for all concurrent threads
            
            fallback_active = True
            ai_response_text = (
                "The AI verification network is temporarily offline. "
                "We matched your query to local references, but could not compile the structural summary."
            )

    # 5. Package tracking summary strings for the Final Aggregator node
    if fallback_active:
        worker_summary = f"Aborted or degraded educational query execution due to network/circuit breaks."
        ui_message = f"⚠️ **Finance QA Notice**\n{ai_response_text}"
    else:
        worker_summary = f"Answered educational query using verified source documents. Attributions: {', '.join(sources)}"
        ui_message = f"💬 **Finance QA Answer:**\n{ai_response_text}"

    extracted_payload = {
        "answer": ai_response_text,
        "attributions": sources,
        "worker_result_summary": worker_summary,
        "fallback_active": fallback_active,
        "circuit_tripped": circuit_tripped
    }
    
    # 6. Push state updates back into LangGraph and route directly into the waiting room barrier
    return Command(
        update={
            "finance_qa_data": extracted_payload,
            "messages": [("assistant", ui_message)]
        },
        goto="waiting_room"
    )

# Resilient Wealth AI: Multi-Agent Financial Orchestrator

An enterprise-grade, concurrent multi-agent system built on **LangGraph Core**, **Streamlit**, and **Local FAISS Vector RAG**. The system orchestrates 5 specialized backend agents via a centralized Supervisor router, utilizing shared-heap circuit breakers, exponential backoff retries, and high-performance process-level TTL caching layers.

---

## 🏗️ Architecture & Component Boundaries

The system manages individual worker sandboxes, coordinating execution across distinct specialized nodes:

### 1. Core Workflow Engine Nodes
* **Supervisor Router:** Evaluates incoming user intent strings alongside injected UI runtime configuration context footprints. Uses structured token generation paths to route tasks sequentially or concurrently via `langgraph.types.Send` fan-outs.
* **Market Analysis Agent:** Interfaces with financial APIs (`yfinance`) to aggregate technical market structures. Uses an internal 15-minute process heap cache.
* **Media Sentiment Agent:** Collects text streaming media feeds for target ticker assets, synthesizing consensus strings with a short 3-minute TTL window to preserve narrative freshness.
* **Finance Q&A RAG Agent:** Queries a local persistent FAISS database vector store to deliver educational concept breakdowns. Features strict source file bibliographies.
* **Goal Planning Worker:** Executes pure, deterministic future value math equations on the local CPU thread. Requires no network overhead.
* **Executive Aggregator:** Integrates multiple worker payload dictionaries, checks structural data constraints, filters omitted fields, and packages the final report for the UI.

---

## 📡 Operational Resiliency & Guardrails

The application isolates network boundaries using a dedicated resilience pattern to ensure system safety and high availability under heavy user loads:

### 1. Multi-Threaded Process Heap Cache
To protect external data tiers and OpenAI API allocations during multi-turn chats, the architecture maintains two decoupled global thread-safe cache dictionaries protected by `threading.Lock()` interfaces:
* `GLOBAL_MARKET_CACHE`: 15-minute Time-To-Live (TTL) tracking raw numeric metrics.
* `GLOBAL_NEWS_SUMMARY_CACHE`: 3-minute strict TTL tracking generated text summary strings.

### 2. State-Machine Circuit Breakers
Managed via a centralized thread-safe singleton registry (`api_resilience_registry`). If an external endpoint throws 3 consecutive networking exceptions, the breaker shifts state to `OPEN`:
* **Tripped Boundary Behavior:** Instantly fast-fails incoming requests for that endpoint without making outbound network requests, immediately routing execution to an expired stale cache rescue loop or presenting a clean user notice banner.
* **Cooldown Phase:** Enforces a 20-to-45-second cooldown block before transitioning back to `HALF_OPEN` for atomic recovery checks.

---

## ▶️ Local Development

### Standard Native Local Deployment

1.  **Initialize virtual environment wrapper**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```
2.  **Synchronize dependency requirements**
    ```bash
    pip install --upgrade pip
    pip install -r requirements.txt
    ```
3.  **Boot application dashboard server**
    ```bash
    python -m streamlit run app_dashboard.py
    ```

### Containerized Production Deployment

1.  **Update .env file with OpenAI key**
    ```bash
    OPENAI_API_KEY="sk-proj-..."
    ```
2.  **Initialize a Local Python Environment (For Ingestion Only)**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```
3.  **Compile the Vector Knowledge Base (The RAG Build)**
    ```bash
    python -m src.rag.build_global_kb
    ```
    The Result: A fresh `production_faiss_index/` folder appears at the absolute root level of their local project directory.
4.  **Build the Isolated Docker Capsule**
    ```bash
    docker build -t ai_finance_assistant:latest .
    ```
5.  **Boot and run the application anywhere**
    ```bash
    docker run -d -p 8501:8501 -e OPENAI_API_KEY="sk-proj-..." ai_finance_assistant:latest
    ```
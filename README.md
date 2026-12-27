# FarmerAI Backend — Production Multi-Agent Agricultural & Financial AI Platform

![Version](https://img.shields.io/badge/version-1.2.0-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116%2B-green)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-orange)
![Gemini & Groq](https://img.shields.io/badge/LLM-Gemini%20%2B%20Groq%20Fallback-purple)
![Two-Tier Memory](https://img.shields.io/badge/Memory-Redis%20%2B%20SQLite%2FPostgres-red)

🌐 **Live Web Application:** [https://farmer-ai-frontend.vercel.app/](https://farmer-ai-frontend.vercel.app/)  
🎨 **Frontend Repository:** [https://github.com/saikiran9346/FarmerAI_frontend](https://github.com/saikiran9346/FarmerAI_frontend)

A production-hardened, **async Multi-Agent Agricultural and Financial AI Backend** built with **FastAPI, LangGraph, Google Gemini + Groq automatic fallback, Two-Tier Memory (Redis + SQLite/PostgreSQL), and Firebase JWT Security**. The platform dynamically routes multilingual farmer inquiries (text, voice, and crop leaf images) across specialized agents, maintains persistent cross-session farmer profiles, and runs an autonomous background weather alert worker.

---

## 🔗 Project Ecosystem

| Component | Repository / URL | Description |
| :--- | :--- | :--- |
| **⚙️ Backend System** | *This Repository* | Async LangGraph Multi-Agent API, SSE Streaming, Two-Tier Memory, Security & Alerts |
| **🎨 Frontend App** | [**FarmerAI_frontend**](https://github.com/saikiran9346/FarmerAI_frontend) | React 19 + Vite UI with SSE Streaming, Crop Image Upload, Dashboard & 11-Lang Voice |
| **🌐 Live Web App** | [**farmer-ai-frontend.vercel.app**](https://farmer-ai-frontend.vercel.app/) | Production deployment hosted on Vercel |

---

## 🌍 Problem Statement & Why Agentic AI?

**The Overlooked Real-World Problem:**  
Millions of smallholder farmers deal with scattered weather and soil data, regional language barriers across Indian states, opaque agricultural loan/EMI terms, and passive apps that wait to be queried instead of watching weather risks for their specific farm.

**Why Autonomous Multi-Agent Architecture Beats a Single-Prompt Chatbot:**
1. **Context-Aware Intent Routing & Tool Use:** `ConversationalAgent` classifies each query via Pydantic `with_structured_output()` and dispatches it to either **`AgrifactAgent`** (live Open-Meteo forecasts, SoilGrids, MCP tools, multimodal leaf vision) or **`FinancialAgent`** (exact loan/EMI math inside an AST + `python -I` subprocess sandbox).
2. **Self-Reflection Guardrail Node:** Every response passes through a LangGraph guardrail node verifying regional language/script alignment and safe agronomic advice before streaming back over SSE.
3. **Cross-Session Farm Memory (Zero Re-Explaining):** Asynchronous background extraction (`summary_service.py`) pulls structured farm facts (`crops`, `land_size`, `district`, `loan_amount`, `loan_emi`) into two-tier persistence (`Redis` L1 cache + `SQLite/PostgreSQL` L2 store).
4. **Autonomous Proactive Monitoring:** `WeatherAlertWorker` periodically deduplicates farmer districts, fetches live Open-Meteo forecasts, applies per-user cooldowns, and writes concise farm-tailored alerts for the Farm Intelligence Dashboard.

---

## ⚡ Live Demo Walkthrough (60 Seconds)

1. Open **[farmer-ai-frontend.vercel.app](https://farmer-ai-frontend.vercel.app/)** and sign in with **Continue with Google** (or Email/Password). *(First request may take ~20–30s if the free Render backend is waking from sleep.)*
2. **Agronomy + Automatic Profile Extraction:**  
   Send: `"I grow Paddy on 4 acres in Guntur, Andhra Pradesh with a ₹1,50,000 KCC loan at 7% interest. Which crops fit this season?"`  
   → Observe live SSE routing stages, the **Agri Expert** badge, and the **Farm Intelligence Dashboard** populating `Guntur`, `Paddy`, `4 acres`, and `₹1,50,000`.
3. **Financial Agent + Sandboxed Python Execution:**  
   Send: `"Calculate my exact monthly EMI for a ₹2,00,000 tractor loan at 8.5% annual interest for 3 years."`  
   → Routes to **Financial Agent** and computes exact math via the sandboxed `code_interpreter`.
4. **Multimodal Crop Leaf Diagnosis:**  
   Click the **📷 Camera** button in chat, upload any leaf photo (`<= 5 MB`), and ask `"Diagnose this crop leaf and suggest treatment."`
5. **Proactive Weather Alerts & 11-Language Voice:**  
   Click **Refresh Advisories** in the right panel to run a live Open-Meteo advisory check for the extracted district, or test **🎙️ Voice Input** / **🔊 Speak** in Telugu, Hindi, Tamil, Kannada, or English.

---

## 🚀 Key Engineering Features

- **🤖 Multi-Agent Orchestration & Guardrails (LangGraph)**
  - **Conversational Orchestrator (`ConversationalAgent`)**: Performs Pydantic-enforced structured intent classification (`with_structured_output()`), tracks `agent_used` (`financial`, `agrifact`, `conversational`), and passes every reply through a **Self-Reflection Guardrail Node** checking language/script alignment and agronomic safety.
  - **Shared `BaseToolAgent` (`utils/base.py`)**: Reusable async/sync ReAct tool-calling `StateGraph` with a `max_steps` loop guardrail inherited by both domain specialists.
  - **Agricultural Expert (`AgrifactAgent`)**: Handles weather forecasts, SoilGrids soil analysis, policies, disaster alerts, and **multimodal crop leaf image diagnosis** (`aanalyze_image`).
  - **Financial Expert (`FinancialAgent`)**: Handles KCC loan math, monthly EMI calculations, schemes, and market queries via a sandboxed Python interpreter.
- **⚡ Multi-Provider LLM Resilience (`utils/llm_factory.py`)**
  - Supports **Google Gemini** (`gemini-3.5-flash-lite`), **Groq** (`groq/openai/gpt-oss-120b` using native `method="json_schema"`), and **OpenAI** with **automatic rate-limit / error fallback**.
  - Conditional **Langfuse** observability (`CallbackHandler`) automatically activates when Langfuse keys are configured.
- **🌊 Full Async Concurrency & SSE Streaming**
  - Native `async` LangGraph (`ainvoke` / `astream`) and `redis.asyncio` prevent event-loop blocking.
  - `POST /chat/stream` streams real-time **Server-Sent Events** (`status`, `token`, `done`) for responsive UX.
- **🧠 Two-Tier Durable Memory Pipeline**
  - **L1 Hot Cache (Redis)**: Bounded 10-message sliding window (`LIST` + `LTRIM`) with 24h TTL and `O(K)` per-user `SET` conversation indexing (`user:{uid}:conversations`, eliminating `KEYS` scans). Gracefully degrades to DB-only mode if Redis is unreachable.
  - **L2 Durable Storage (SQLAlchemy 2.0 Async)**: Local **SQLite** (`aiosqlite`) out of the box and **PostgreSQL** (`asyncpg`) via `DATABASE_URL`—persisting conversations, rolling summaries, proactive alerts, and **cross-session farmer profiles** (`crops`, `land_size`, `district`, `loan_amount`, `loan_emi`).
- **🌦️ Autonomous Background Weather Alert Worker & Live Tool Fallback**
  - `WeatherAlertWorker` periodically polls **Open-Meteo** once per unique farmer district, applies a 6-hour cooldown per user/district, and stores tailored 2-sentence alerts via `NotificationService`.
  - `utils/tool_utils.py` includes a live async **Open-Meteo weather & geocoding fallback** when the external MCP WebSocket server is unavailable.
- **🔒 Production Security & Sandboxing**
  - **Firebase JWT Verification (`utils/auth.py`)**: Validates `Authorization: Bearer <id_token>` headers and prevents cross-user IDOR (`401`/`403`).
  - **Sandboxed `code_interpreter` (`utils/sandbox.py`)**: Two-layer AST allowlist (blocking `os`, `subprocess`, `open`, `eval`, `exec`, and dunder escapes) + isolated `python -I` subprocess with `env={}` and a 5s timeout.
  - **Strict CORS**: Configured via `ALLOWED_ORIGINS`.

---

## 📁 Project Structure

```text
FarmerAI/
├── agents/
│   ├── convo_agent.py                  # LangGraph orchestrator, guardrail node & SSE streaming
│   ├── financial_agent.py              # Financial & EMI specialist (BaseToolAgent subclass)
│   ├── agrifact_agent.py               # Agronomy, weather & multimodal vision specialist
│   ├── summary_service.py              # Rolling summary & structured ArtefactList extractor
│   └── notification_service.py         # Concise personalized agronomic alert generator
├── services/
│   ├── database.py                     # Async SQLAlchemy ORM (SQLite / PostgreSQL)
│   ├── redis_conversation_manager.py   # Sync & Async Redis managers with SET indexing
│   ├── memory_coordinator.py           # Two-tier L1 Redis + L2 DB write-through coordinator
│   ├── alert_worker.py                 # Periodic background Open-Meteo weather alert worker
│   └── background_tasks.py             # Async summary & profile extraction tasks
├── utils/
│   ├── base.py                         # Shared BaseToolAgent StateGraph & SubAgentDecision
│   ├── llm_factory.py                  # Gemini/Groq/OpenAI factory, 429 fallback & Langfuse
│   ├── auth.py                         # Firebase Bearer JWT verification & anti-IDOR guards
│   ├── sandbox.py                      # AST validator & isolated subprocess Python sandbox
│   └── tool_utils.py                   # Sandboxed math, MCP WebSocket & Open-Meteo fallback
├── tests/                              # Automated pytest suite (Phases A–E, 21 tests)
├── main.py                             # FastAPI entrypoint, lifespan & REST/SSE routes
├── config.py                           # Pydantic env config & MCP tool discovery
├── requirements.txt                    # Python dependencies
├── dockerfile / docker-compose.yml     # Containerization
└── README.md
```

---

## 🛠️ Installation & Local Setup

### Prerequisites
- **Python 3.10+**
- **Google Gemini API Key** and/or **Groq API Key**
- *(Optional)* **Redis** (local or Upstash) and **PostgreSQL** (defaults to local `farmerai.db` SQLite if omitted)

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/saikiran9346/FarmerAI_backend.git
cd FarmerAI_backend

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and fill in your values:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
MODEL_NAME=gemini-3.5-flash-lite
FALLBACK_MODEL_NAME=groq/openai/gpt-oss-120b
MAX_OUTPUT_TOKENS=4096

# Storage (Redis L1 cache optional; SQLite local or PostgreSQL URL for production)
REDIS_URL=rediss://default:password@your-upstash-host:6379
DATABASE_URL=sqlite+aiosqlite:///./farmerai.db

# MCP Tool Server
MCP_WEBSOCKET_URL=wss://caponemcp-production.up.railway.app/mcp

# Security & Auth
FIREBASE_PROJECT_ID=farmerai-8cb32
REQUIRE_AUTH=true
ALLOWED_ORIGINS=http://localhost:5173,https://farmer-ai-frontend.vercel.app

# Background Alerts & Server
ENABLE_ALERT_WORKER=true
ALERT_POLL_INTERVAL_SECONDS=1800
PORT=7000
DEBUG=false
```

### 3. Run the Backend
```bash
python main.py
# Server runs at http://localhost:7000
```

Or with Docker:
```bash
docker build -t farmerai-backend .
docker run -p 7000:7000 --env-file .env farmerai-backend
```

---

## 📡 API Endpoints

| Method & Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /health` | Public | Service health & loaded tool count |
| `POST /chat` | Bearer JWT | Async multi-agent chat (text or `image_data`) |
| `POST /chat/stream` | Bearer JWT | SSE stream emitting `status`, `token`, and `done` events |
| `GET /profile/{user_id}` | Bearer JWT | Fetch persistent cross-session farmer profile |
| `GET /alerts/{user_id}` | Bearer JWT | Fetch proactive weather alerts for the user |
| `POST /alerts/{user_id}/refresh` | Bearer JWT | Trigger live Open-Meteo check & generate advisory |
| `POST /alerts/{user_id}/{alert_id}/read` | Bearer JWT | Mark an alert as read |
| `GET /conversations/{user_id}` | Bearer JWT | List user's conversations |
| `GET /conversations/{user_id}/{conversation_id}` | Bearer JWT | Fetch conversation history & summary |
| `DELETE /conversations/{user_id}/{conversation_id}` | Bearer JWT | Delete a conversation from Redis & DB |
| `POST /conversation/summary` | Bearer JWT | Generate/update rolling conversation summary |
| `POST /conversation/artefacts` | Bearer JWT | Extract structured farm profile artefacts |
| `POST /notification` | Bearer JWT | Generate a 2-sentence alert from artefacts + event text |
| `GET /tools` \| `POST /tools/test` | Public / JWT | List available tools / test a specific tool |

---

## 🧪 Testing Suite

Run the complete automated `pytest` suite (21 tests covering structured outputs, routing, guardrails, 429 fallback, async Redis `SET` indexing, SSE streaming, two-tier recovery, background weather worker, AST/subprocess sandboxing, Firebase JWT & anti-IDOR, and multimodal image handling):

```bash
pytest tests -v
```

---

## 🏗️ Architecture Flow

```mermaid
flowchart TD
    User([Farmer Client]) -->|Firebase JWT + Text/Voice/Image| API["FastAPI (/chat or /chat/stream)"]
    API -->|Auth & Anti-IDOR| Auth[Firebase JWT Verifier]
    API -->|L1 Hot Cache| Redis[(Redis LIST & SET)]
    API -->|L2 Durable Store| DB[(SQLite / PostgreSQL)]
    API --> Orchestrator[ConversationalAgent - LangGraph]

    Orchestrator -->|Loan / EMI / Market| FinAgent[FinancialAgent + Sandboxed Python]
    Orchestrator -->|Weather / Soil / Disease Image| AgriAgent[AgrifactAgent + MCP / Open-Meteo / Vision]
    Orchestrator -->|Greeting / General| Direct[Direct Multilingual Reply]

    FinAgent --> Guardrail[Guardrail Self-Reflection Node]
    AgriAgent --> Guardrail
    Direct --> Guardrail

    Guardrail -->|SSE Stream / JSON| User
    API -.->|Async Background| Extractor[Profile & Summary Extractor]
    Extractor --> DB
    Worker[WeatherAlertWorker] -->|Live Open-Meteo| DB
```

---

## 📄 License

This project is licensed under the MIT License.

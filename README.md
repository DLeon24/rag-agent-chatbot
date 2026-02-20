# RAG-Powered Sales Assistant with LangChain Agents

## Table of Contents

- [Technical Description](#technical-description)
- [Architecture Overview](#architecture-overview)
- [Technologies & Cloud Services](#technologies--cloud-services)
- [Project Structure](#project-structure)
- [Basic Agent vs ReAct Agent — Comparison](#basic-agent-vs-react-agent--comparison)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Running the Application](#running-the-application)
- [API Reference & Usage Examples](#api-reference--usage-examples)
- [Frontend with v0, Lovable or Similar Services](#frontend-with-v0-lovable-or-similar-services)
- [Docker Deployment](#docker-deployment)
- [Security Considerations & Best Practices](#security-considerations--best-practices)

---

## Technical Description

This project is a **REST API backend** that exposes two conversational AI agents as HTTP endpoints, both designed to act as a **sales assistant for AIPerupe Academy**. The agents answer user questions by retrieving context from a domain-specific knowledge base (a PDF document) that has been chunked, embedded, and stored in a **Supabase** vector database (powered by **pgvector**).

The system implements the full **Retrieval-Augmented Generation (RAG)** pipeline:

1. **Document ingestion** — Loads a PDF, splits it into overlapping chunks, generates OpenAI embeddings, and stores them in Supabase.
2. **Basic Agent (v1)** — A classic `RetrievalQA` chain that retrieves the top-k most similar chunks via Supabase's built-in vector similarity search and feeds them as context to GPT-4o-mini.
3. **ReAct Agent (v2)** — A tool-augmented LangChain agent that follows the **Reasoning + Acting** pattern. It decides *when* and *how* to query the knowledge base using a custom search tool, giving it more autonomous decision-making capability.

The API is built with **FastAPI** and is designed to be consumed by a frontend application; a `FRONT_END_URL` environment variable is used for CORS (see `api.py`).

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                         Frontend (optional)                       │
└──────────────────────┬───────────────────────────────────────────┘
                       │  HTTP POST /chat/v1 or /chat/v2
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend (api.py)                      │
│                                                                  │
│  ┌─────────────────┐    ┌──────────────────────┐                │
│  │  GET /rag        │    │  GET /health          │               │
│  │  (Ingest PDF)    │    │  (Status check)       │               │
│  └─────────────────┘    └──────────────────────┘                │
│                                                                  │
│  ┌─────────────────────────┐  ┌─────────────────────────────┐   │
│  │  POST /chat/v1           │  │  POST /chat/v2               │  │
│  │  basic_agent.py          │  │  react_agent.py              │  │
│  │  (RetrievalQA Chain)     │  │  (ReAct Agent + Tools)       │  │
│  └────────────┬────────────┘  └──────────────┬──────────────┘   │
│               │                               │                  │
│               ▼                               ▼                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │              OpenAI API (Embeddings + LLM)               │    │
│  │    text-embedding-ada-002  |  gpt-4o-mini  |  gpt-4       │   │
│  └─────────────────────────────────────────────────────────┘    │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│                   Supabase (PostgreSQL + pgvector)                │
│                                                                  │
│  Table: documents_langchain_sales_assistant                      │
│  ┌──────┬─────────┬──────────┬──────────────────┐               │
│  │  id  │ content │ metadata │ embedding(1536)  │               │
│  └──────┴─────────┴──────────┴──────────────────┘               │
│                                                                  │
│  Function: match_documents_langchain_sales_assistant             │
│  (cosine similarity search via <=> operator)                     │
└──────────────────────────────────────────────────────────────────┘
```

**Key points:**

- **No message queues or event-driven architecture** — This is a synchronous request/response API. Each chat request is processed inline.
- **Single-service deployment** — The entire backend runs as a single FastAPI process (not microservices). Both agents are initialized at startup via the `lifespan` context manager.
- **Stateless** — The API does not persist conversation history. Each request is independent. A `session_id` field exists in the request schema for future history support but is not currently used.

---

## Technologies & Cloud Services

| Layer                | Technology                                                                                   |
| -------------------- | ---------------------------------------------------------------------------------------------|
| **Web Framework**    | FastAPI 0.115 + Uvicorn 0.32                                                                 |
| **LLM Provider**     | OpenAI (GPT-4o-mini, GPT-4 via `langchain-openai`)                                                |
| **Embeddings**       | OpenAI `text-embedding-ada-002` (1536 dimensions)                                            |
| **Agent Framework**  | LangChain (see `requirements.txt`: langchain, langchain-core, langchain-community, langchain-classic, langchain-openai) |
| **Vector Database**  | Supabase (PostgreSQL + pgvector extension)                                                   |
| **PDF Processing**   | PyPDF 5.1 via `langchain_community.document_loaders.PyPDFLoader`                             |
| **Text Splitting**   | `RecursiveCharacterTextSplitter` (chunk_size=500, chunk_overlap=200) in `rag.py` |
| **Validation**       | Pydantic v2.9                                                                                |
| **Containerization** | Docker (Python 3.11-slim base image)                                                         |
| **Language**         | Python 3.11+                                                                                 |

---

## Project Structure

```
.
├── api.py                      # FastAPI application — defines all HTTP endpoints
├── basic_agent.py              # v1 agent: RetrievalQA chain (classic RAG)
├── react_agent.py              # v2 agent: ReAct agent with tool-based search
├── rag.py                      # RAG ingestion pipeline (PDF → chunks → embeddings → Supabase)
├── requirements.txt            # Python dependencies with pinned versions
├── Dockerfile                  # Production container image definition
├── build.sh                    # Docker build helper script (multi-arch: arm64/amd64)
├── .env                        # Environment variables (not in repo; see .gitignore)
├── .gitignore
├── .dockerignore               # Excludes .env, venv, README, etc. from build context
├── knowledge-base/
│   └── AIPerupe_Academy.pdf          # PDF loaded by rag.py (path: knowledge-base/AIPerupe_Academy.pdf)
├── supabase-scripts/
│   └── script.sql             # pgvector table and match_documents_langchain_sales_assistant function
└── ui-chatbot/
    └── prompt.txt             # Prompt template for connecting a frontend to the API
```

---

## Basic Agent vs ReAct Agent — Comparison

| Aspect                   | Basic Agent (v1) — `basic_agent.py`                 | ReAct Agent (v2) — `react_agent.py`                     |
| ------------------------ | --------------------------------------------------- | -------------------------------------------------------- |
| **Architecture**         | `RetrievalQA` chain (linear pipeline)               | LangChain `create_agent` with tools (ReAct-style loop)   |
| **LLM Model**           | `gpt-4o-mini`                                       | `gpt-4`                                                  |
| **Retrieval Method**     | `SupabaseVectorStore.as_retriever()` with `query_name="match_documents_langchain_sales_assistant"` (server-side) | Fetches all rows from `documents_langchain_sales_assistant`, cosine similarity in Python (NumPy), returns top 5 |
| **Decision-Making**      | None — always retrieves then answers (fixed pipeline) | Autonomous — the agent *decides* whether to call the search tool, what query to use, and can reason about the results before answering |
| **Retrieval Count**      | Top 5 documents (`search_kwargs={"k": 5}`)          | Top 5 documents (hardcoded in `search_knowledge_base`)    |
| **Prompt Customization** | Custom `PromptTemplate` injected into the chain      | System prompt defined in `create_agent()` call            |
| **Temperature**          | 0.7 (explicitly set in code)                         | Not explicitly set in code (uses model/framework default) |
| **API Endpoint**         | `POST /chat/v1`                                      | `POST /chat/v2`                                           |
| **Invocation Format**    | `agent.invoke({"query": "..."})` → returns `{"result": "..."}` | `agent.invoke({"messages": [...]})` → returns `{"messages": [...]}` |
| **Performance**          | **Faster** — single LLM call, server-side vector search | **Slower** — multiple LLM calls (reasoning steps), client-side similarity computation over all documents |
| **Scalability**          | **Better** — Supabase handles vector search efficiently at scale | **Worse** — fetching all rows from the database does not scale with large document collections |
| **Flexibility**          | Low — rigid retrieve-then-answer pipeline             | High — can be extended with multiple tools (web search, calculators, APIs, etc.) |
| **Error Handling**       | Basic (try/catch in API layer)                        | Built into the agent loop + API layer                     |

### Summary

- **Use v1 (Basic Agent)** when you need fast, predictable responses and the question-answer pattern is straightforward.
- **Use v2 (ReAct Agent)** when you need multi-step reasoning, the ability to combine multiple tools, or more autonomous behavior. Note that the current v2 implementation has a scalability concern: it loads all documents into memory for similarity search instead of using Supabase's native vector search function. This should be refactored for production use.

---

## Prerequisites

- **Python 3.11+**
- **OpenAI API key** with access to `gpt-4o-mini`, `gpt-4` and `text-embedding-ada-002`
- **Supabase project** with the pgvector extension enabled
- **Docker** (optional, for containerized deployment)

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/DLeon24/rag-agent-chatbot.git
cd rag-agent-chatbot
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate   # macOS / Linux
# venv\Scripts\activate    # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root with the following variables:

```env
OPENAI_API_KEY=<YOUR_OPENAI_API_KEY>
SUPABASE_URL=<YOUR_SUPABASE_PROJECT_URL>
SUPABASE_SERVICE_KEY=<YOUR_SUPABASE_SERVICE_ROLE_KEY>
FRONT_END_URL=<YOUR_FRONTEND_URL>
```

| Variable               | Description                                                  | Required |
| ---------------------- | ------------------------------------------------------------ | -------- |
| `OPENAI_API_KEY`       | Your OpenAI API key. Get it from https://platform.openai.com/api-keys. Needs access to `gpt-4o-mini`, `gpt-4` and `text-embedding-ada-002`. | Yes      |
| `SUPABASE_URL`         | Your Supabase project URL (e.g. `https://abcdefg.supabase.co`). Found in **Project Settings > API**. | Yes      |
| `SUPABASE_SERVICE_KEY` | Supabase **service_role** key (grants full DB access, bypasses RLS). Found in **Project Settings > API > Service Role Key**. | Yes      |
| `FRONT_END_URL`        | The URL of your frontend application, used for CORS whitelist (e.g. `https://my-chat.vercel.app`). If you don't have a frontend, leave it as an empty string `""`. | No       |

### 5. Set Up Supabase Database

Configure your Supabase project to store and search vector embeddings:

1. Open your Supabase project dashboard at [https://supabase.com/dashboard](https://supabase.com/dashboard).
2. Navigate to **SQL Editor** (left sidebar).
3. Copy the contents of `supabase-scripts/script.sql` from this repository.
4. Paste the script into the SQL Editor.
5. Click **Run** to execute it.

This will enable the `pgvector` extension, create the `documents_langchain_sales_assistant` table, and register the `match_documents_langchain_sales_assistant` similarity search function.

### 6. Start the Server

```bash
python api.py
```

---

## Running the Application

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### Ingest the Knowledge Base

Before using the chat endpoints, you **must** ingest the PDF into the vector store. With the server running, call the `/rag` endpoint:

```bash
curl http://localhost:8000/rag
```

This loads `knowledge-base/AIPerupe_Academy.pdf`, splits it into chunks, generates embeddings via OpenAI, and stores them in Supabase. You only need to do this **once** (or whenever the PDF content changes). Expected response:

```json
{
  "success": true,
  "message": "RAG pipeline completed successfully",
  "chunks_indexed": <number_of_chunks>
}
```

> The value of `chunks_indexed` depends on the PDF length and the chunking parameters (`chunk_size=500`, `chunk_overlap=200`).

Once this step is complete, the `/chat/v1` and `/chat/v2` endpoints are ready to use.

---

## API Reference & Usage Examples

### Root

```bash
curl http://localhost:8000/
```

Returns a JSON with `message`, `version`, and `status` (see `api.py`).

### Health Check

```bash
curl http://localhost:8000/health
```

Response:

```json
{
  "status": "healthy",
  "basic_agent_loaded": true,
  "react_agent_loaded": true
}

```

### Chat with Basic Agent (v1)

```bash
curl -X POST http://localhost:8000/chat/v1 \
  -H "Content-Type: application/json" \
  -d '{"message": "What programs does AIPerupe Academy offer?"}'
```

Response:

```json
{
  "response": "AIPerupe Academy offers several programs including...",
  "success": true,
  "error": null
}
```

### Chat with ReAct Agent (v2)

```bash
curl -X POST http://localhost:8000/chat/v2 \
  -H "Content-Type: application/json" \
  -d '{"message": "Who are the teachers at AIPerupe Academy and what do they specialize in?"}'
```

Response:

```json
{
  "response": "Based on the information in our knowledge base, the teachers at AIPerupe Academy include...",
  "success": true,
  "error": null
}
```

### Error Response Example

```json
{
  "response": "Sorry, there was an error processing your message.",
  "success": false,
  "error": "Connection to Supabase timed out"
}
```

---

## Frontend with v0, Lovable or Similar Services

You can use AI-powered UI generators (e.g. v0, Lovable, Bolt) to build a chat frontend that calls this API.

### Expose Your Backend with ngrok

Cloud-based tools cannot reach `localhost`. Expose your server with [ngrok](https://ngrok.com):

1. Install ngrok and ensure the FastAPI server is running on port 8000.
2. Run: `ngrok http 8000`
3. Use the public URL (e.g. `https://xxxx.ngrok-free.app`) as the backend base URL.

### Generate the Frontend

The `ui-chatbot/` folder contains everything you need to get started:

- **`ui-sample.png`** — A reference screenshot of a chat interface you can use as visual inspiration.
- **`prompt.txt`** — A ready-to-use prompt that describes the interface and how it should connect to this API.

**Steps:**

1. Open your preferred AI UI tool (v0, Lovable, Bolt, etc.).
2. Upload the `ui-chatbot/ui-sample.png` image as a visual reference.

   ![Reference chat interface](ui-chatbot/ui-sample.png)

3. Copy the prompt from `ui-chatbot/prompt.txt` and paste it into the tool.
4. **Replace the endpoint URL** in the prompt with your ngrok backend URL followed by the chat endpoint, for example:
   - `https://xxxx-xx-xx-xx-xxx.ngrok-free.app/chat/v1` — to use the Basic Agent
   - `https://xxxx-xx-xx-xx-xxx.ngrok-free.app/chat/v2` — to use the ReAct Agent
5. Generate the interface and deploy it.

> **Tip:** If you deploy the frontend (e.g. on Vercel), remember to set the `FRONT_END_URL` environment variable in your `.env` file to the deployed URL so that CORS allows the requests.

---

## Docker Deployment

Once everything is tested and working locally, you can build a Docker image to deploy the application to any cloud provider (AWS, GCP, Azure, DigitalOcean, etc.) or VPS.

### Build the Image

From the project directory (see `build.sh`):

```bash
./build.sh <dockerhub_user> <version> <arch>
# Example: ./build.sh myuser 1.0.0 amd64
# Image is tagged as <dockerhub_user>/<project_directory_name>:<version>
```

Or build manually:

```bash
docker build -t <your-image-name>:<version> .
```

### Run the Container Locally (to verify before deploying)

```bash
docker run -d \
  --name <container-name> \
  -p 8000:8000 \
  --env-file .env \
  <your-image-name>:<version>
```

### Push to Docker Hub (for cloud deployment)

```bash
docker push <dockerhub_user>/<image-name>:<version>
```

Then pull and run the image on your cloud provider or VPS of choice.

> **Note:** `.dockerignore` excludes `.env` from the build context (see `.dockerignore`). Pass environment variables at runtime via `--env-file` or `-e`.

---

## Security Considerations & Best Practices

### Secrets Management

- **Never commit `.env` files.** The `.gitignore` is correctly configured to exclude them, but always verify before pushing.
- **Rotate API keys** if they are ever exposed in version control, logs, or error messages.
- In production, use a secrets manager (e.g., AWS Secrets Manager, GCP Secret Manager, or Docker Secrets) instead of `.env` files.

### CORS Configuration

- In `api.py`, CORS is set with `allow_origins=["*", front_end_url]`. For production, restrict to your frontend domain (e.g. use only `front_end_url` when set).

### Supabase Service Key

- The `SUPABASE_SERVICE_KEY` grants **full database access**, bypassing Row Level Security. In production, consider:
  - Using the `anon` key with proper RLS policies for read-only operations.
  - Creating a dedicated database role with minimal required permissions.

### Agent Scalability (v2)

- The ReAct agent (`react_agent.py`) fetches **all rows** from the `documents_langchain_sales_assistant` table and computes cosine similarity in Python. This is a scalability risk:
  - For small knowledge bases (< 1,000 documents), this works fine.
  - For larger datasets, refactor to use Supabase's native `match_documents_langchain_sales_assistant` function (server-side pgvector search) like the basic agent does.

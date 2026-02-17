"""
REST API for Agents - AI-ACADEMY
Exposes the agent via HTTP endpoints for frontend consumption
"""
from contextlib import asynccontextmanager
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from basic_agent import create_basic_agent
from rag import run_rag_pipeline
from react_agent import create_react_agent


# Frontend URL for CORS
front_end_url = os.getenv("FRONT_END_URL")

# Global agent instances
react_agent = None
basic_agent = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages application lifespan"""
    # Startup
    global basic_agent, react_agent
    print("🚀 Starting API server...")
    print("⏳ Loading Agents...")
    try:
        basic_agent = create_basic_agent()
        print("✅ Basic agent (v1) loaded successfully!")
    except Exception as e:
        print(f"❌ Basic agent (v1) not loaded: {e}")
        raise
    try:
        react_agent = create_react_agent()
        print("✅ ReAct agent (v2) loaded successfully!")
    except Exception as e:
        print(f"⚠️ ReAct agent (v2) not loaded: {e}")
        react_agent = None
    yield
    # Shutdown (if resource cleanup is needed)
    print("👋 Closing server...")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="Chatbot API",
    description="API for ReAct agent",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS to allow requests from Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*", front_end_url],  # In production, specify frontend domain
    allow_credentials=True, # Allow cookies/authentication
    allow_methods=["*"], # Allow all HTTP methods
    allow_headers=["*"], # Allow all headers
)

# Request model
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None  # For future history implementations

# Response model
class ChatResponse(BaseModel):
    response: str
    success: bool
    error: Optional[str] = None


@app.get("/")
async def root():
    """Root endpoint to verify API is working"""
    return {
        "message": "Chatbot API is working",
        "version": "1.0.0",
        "status": "online"
    }

@app.get("/health")
async def health():
    """Health endpoint for monitoring"""
    return {
        "status": "healthy",
        "basic_agent_loaded": basic_agent is not None,
        "react_agent_loaded": react_agent is not None,
    }


@app.get("/rag")
async def rag():
    """
    GET endpoint that runs the RAG pipeline: load PDF, split, embed and store in Supabase.
    """
    try:
        chunks_count = run_rag_pipeline()
        return {
            "success": True,
            "message": "RAG pipeline completed successfully",
            "chunks_indexed": chunks_count,
        }
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        print(f"❌ RAG pipeline error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/v1", response_model=ChatResponse)
async def chat_v1(request: ChatRequest):
    """
    POST /chat/v1: uses the basic RAG agent (basic-agent.py).
    RetrievalQA over the vector store for the sales assistant.
    """
    try:
        if basic_agent is None:
            raise HTTPException(
                status_code=503,
                detail="Basic agent (v1) not initialized. Check server logs.",
            )
        if not request.message or not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")

        result = basic_agent.invoke({"query": request.message.strip()})
        response_text = result.get("result", str(result))
        return ChatResponse(response=response_text, success=True, error=None)
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Chat v1 error: {e}")
        import traceback
        traceback.print_exc()
        return ChatResponse(
            response="Sorry, there was an error processing your message.",
            success=False,
            error=str(e),
        )


@app.post("/chat/v2", response_model=ChatResponse)
async def chat_v2(request: ChatRequest):
    """
    POST /chat/v2: uses the ReAct agent (react_agent.py).
    LangChain agent with tools over the knowledge base for AI-ACADEMY.
    """
    try:
        if not react_agent:
            raise HTTPException(status_code=503, detail="Agent not initialized")

        if not request.message or not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")

        print(f"\n{'='*60}")
        print(f"💬 New query: {request.message}")
        print(f"{'='*60}")

        # Invoke ReAct agent with LangChain v1.0 message format
        result = react_agent.invoke({
            "messages": [
                {"role": "user", "content": request.message}
            ]
        })

        # Agent returns a dict with "messages"; the last one is the assistant reply
        if "messages" in result and len(result["messages"]) > 0:
            last_message = result["messages"][-1]
            if hasattr(last_message, 'content'):
                response = last_message.content
            else:
                response = str(last_message)
        else:
            response = str(result)

        print(f"\n✅ Response generated successfully")
        print(f"{'='*60}\n")

        return ChatResponse(
            response=response,
            success=True,
            error=None
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"\n❌ Error processing message: {str(e)}")
        import traceback
        traceback.print_exc()
        return ChatResponse(
            response="Sorry, there was an error processing your message.",
            success=False,
            error=str(e)
        )

if __name__ == "__main__":
    # Run server
    print("\n" + "="*60)
    print("🚀 Starting FastAPI server...")
    print("="*60)
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )

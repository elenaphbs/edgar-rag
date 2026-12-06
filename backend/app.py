import warnings

warnings.filterwarnings("ignore", message="resource_tracker: There appear to be.*")

import os
from typing import List, Optional

from config import config, setup_logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rag_system import RAGSystem

setup_logging(config.LOG_LEVEL)

# Initialize FastAPI app
app = FastAPI(title="EdgarRAG", root_path="")

# Add trusted host middleware for proxy
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])

# Enable CORS with proper settings for proxy
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Initialize RAG system
rag_system = RAGSystem(config)


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for filing queries"""

    query: str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Response model for filing queries"""

    answer: str
    sources: List[str]
    source_links: List[Optional[str]]
    session_id: str


class FilingStats(BaseModel):
    """Response model for filing statistics"""

    total_filings: int
    total_chunks: int
    filing_titles: List[str]


class ClearSessionRequest(BaseModel):
    """Request model for clearing a session"""

    session_id: str


# API Endpoints


@app.post("/api/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Process a query and return response with sources"""
    try:
        # Create session if not provided
        session_id = request.session_id
        if not session_id:
            session_id = rag_system.session_manager.create_session()

        # Process query using RAG system
        answer, sources, source_links = rag_system.query(request.query, session_id)

        return QueryResponse(
            answer=answer,
            sources=sources,
            source_links=source_links,
            session_id=session_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/filings", response_model=FilingStats)
async def get_filing_stats():
    """Get filing analytics and statistics"""
    try:
        analytics = rag_system.get_filing_analytics()
        return FilingStats(
            total_filings=analytics["total_filings"],
            total_chunks=analytics["total_chunks"],
            filing_titles=analytics["filing_titles"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/clear-session")
async def clear_session(request: ClearSessionRequest):
    """Clear a conversation session"""
    try:
        rag_system.session_manager.clear_session(request.session_id)
        return {"status": "success", "message": "Session cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.on_event("startup")
async def startup_event():
    """Load filings on startup (filings already in Weaviate are skipped)"""
    data_path = config.DATA_PATH
    if os.path.exists(data_path):
        print("Loading filings...")
        try:
            filings, chunks = rag_system.add_filing_folder(
                data_path, clear_existing=False
            )
            print(f"Loaded {filings} new filings with {chunks} chunks")
            analytics = rag_system.get_filing_analytics()
            print(
                f"Knowledge base: {analytics['total_filings']} filings, "
                f"{analytics['total_chunks']} chunks"
            )
        except Exception as e:
            print(f"Error loading filings: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Close the Weaviate connection"""
    rag_system.vector_store.close()


import os
from pathlib import Path

from fastapi.responses import FileResponse

# Custom static file handler with no-cache headers for development
from fastapi.staticfiles import StaticFiles


class DevStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if isinstance(response, FileResponse):
            # Add no-cache headers for development
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response


# Serve static files for the frontend
app.mount("/", StaticFiles(directory="../frontend", html=True), name="static")

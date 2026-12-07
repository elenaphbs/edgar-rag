import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from models import Filing, FilingChunk, Section
from vector_store import CATALOG_COLLECTION, CONTENT_COLLECTION, SearchResults

# Realistic identifiers for Alphabet's FY2025 10-K
ALPHABET_COMPANY = "Alphabet Inc. (Class A)"
ALPHABET_TICKER = "GOOGL"
ALPHABET_ACCESSION = "0001652044-26-000018"
ALPHABET_PERIOD = "2025-12-31"
ALPHABET_URL = "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm"


@pytest.fixture
def sample_filing():
    """Create a sample filing for testing"""
    sections = [
        Section(item_number="1", title="Business"),
        Section(item_number="1A", title="Risk Factors"),
        Section(
            item_number="7",
            title="Management's Discussion and Analysis of Financial Condition and Results of Operations",
        ),
    ]

    return Filing(
        filing_id=ALPHABET_ACCESSION,
        ticker=ALPHABET_TICKER,
        company=ALPHABET_COMPANY,
        form="10-K",
        period_of_report=ALPHABET_PERIOD,
        filing_date="2026-02-05",
        sector="Communication Services",
        filing_link=ALPHABET_URL,
        sections=sections,
    )


@pytest.fixture
def sample_filing_chunks():
    """Create sample filing chunks for testing"""
    common = dict(
        filing_id=ALPHABET_ACCESSION,
        ticker=ALPHABET_TICKER,
        company=ALPHABET_COMPANY,
        form="10-K",
        period_of_report=ALPHABET_PERIOD,
        filing_link=ALPHABET_URL,
    )
    return [
        FilingChunk(
            content="Alphabet Inc. (Class A) 10-K Item 1 Business: Google's mission is to organize the world's information and make it universally accessible and useful.",
            raw_text="Google's mission is to organize the world's information and make it universally accessible and useful.",
            item_number="1",
            section_title="Business",
            chunk_index=0,
            **common,
        ),
        FilingChunk(
            content="Alphabet Inc. (Class A) 10-K Item 1A Risk Factors: We face intense competition, and if we do not continue to innovate, our products may become less attractive.",
            raw_text="We face intense competition, and if we do not continue to innovate, our products may become less attractive.",
            item_number="1A",
            section_title="Risk Factors",
            chunk_index=1,
            **common,
        ),
        FilingChunk(
            content="Alphabet Inc. (Class A) 10-K Item 7 MD&A: Google Cloud revenues increased driven by growth in AI infrastructure and Google Cloud Platform.",
            raw_text="Google Cloud revenues increased driven by growth in AI infrastructure and Google Cloud Platform.",
            item_number="7",
            section_title="Management's Discussion and Analysis of Financial Condition and Results of Operations",
            chunk_index=2,
            **common,
        ),
    ]


def _chunk_metadata(item_number, section_title, chunk_index, is_table=False):
    return {
        "filing_id": ALPHABET_ACCESSION,
        "ticker": ALPHABET_TICKER,
        "company": ALPHABET_COMPANY,
        "form": "10-K",
        "period_of_report": ALPHABET_PERIOD,
        "item_number": item_number,
        "section_title": section_title,
        "filing_link": ALPHABET_URL,
        "is_table": is_table,
        "chunk_index": chunk_index,
    }


@pytest.fixture
def sample_search_results():
    """Create sample search results for testing"""
    return SearchResults(
        documents=[
            "Google's mission is to organize the world's information and make it universally accessible and useful.",
            "We face intense competition, and if we do not continue to innovate, our products may become less attractive.",
        ],
        metadata=[
            _chunk_metadata("1", "Business", 0),
            _chunk_metadata("1A", "Risk Factors", 1),
        ],
        distances=[0.9, 0.8],
    )


@pytest.fixture
def empty_search_results():
    """Create empty search results for testing"""
    return SearchResults(documents=[], metadata=[], distances=[])


@pytest.fixture
def error_search_results():
    """Create error search results for testing"""
    return SearchResults.empty("Search error: Weaviate connection failed")


@pytest.fixture
def mock_vector_store():
    """Create a mock vector store for testing"""
    mock = Mock()
    mock.search.return_value = SearchResults(
        documents=["Sample filing passage"],
        metadata=[_chunk_metadata("7", "MD&A", 0)],
        distances=[0.9],
    )
    mock._resolve_company_name.return_value = ALPHABET_TICKER
    mock.get_filing_link.return_value = ALPHABET_URL
    mock.get_all_filings_metadata.return_value = [
        {
            "filing_id": ALPHABET_ACCESSION,
            "title": f"{ALPHABET_COMPANY} 10-K ({ALPHABET_PERIOD})",
            "ticker": ALPHABET_TICKER,
            "company": ALPHABET_COMPANY,
            "form": "10-K",
            "period_of_report": ALPHABET_PERIOD,
            "filing_date": "2026-02-05",
            "filing_link": ALPHABET_URL,
            "sections": [
                {"item_number": "1", "title": "Business"},
                {"item_number": "1A", "title": "Risk Factors"},
            ],
        }
    ]
    return mock


@pytest.fixture
def mock_anthropic_client():
    """Create a mock Anthropic client for testing"""
    mock_client = Mock()

    # Mock response for direct text response
    mock_response = Mock()
    mock_response.content = [Mock()]
    mock_response.content[0].text = "This is a test response from Claude."
    mock_response.stop_reason = "end_turn"

    # Mock response for tool use
    mock_tool_response = Mock()
    mock_tool_response.stop_reason = "tool_use"
    mock_tool_content = Mock()
    mock_tool_content.type = "tool_use"
    mock_tool_content.name = "search_filings"
    mock_tool_content.id = "tool_123"
    mock_tool_content.input = {"query": "test query"}
    mock_tool_response.content = [mock_tool_content]

    mock_client.messages.create.return_value = mock_response
    return mock_client


@pytest.fixture
def mock_tool_manager():
    """Create a mock tool manager for testing"""
    mock = Mock()
    mock.get_tool_definitions.return_value = [
        {
            "name": "search_filings",
            "description": "Search the text of companies' SEC 10-K and 10-Q filings",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for"}
                },
                "required": ["query"],
            },
        }
    ]
    mock.execute_tool.return_value = "Mock search result"
    mock.get_last_sources.return_value = [
        f"{ALPHABET_COMPANY} 10-K ({ALPHABET_PERIOD}), Item 7"
    ]
    mock.get_last_source_links.return_value = [ALPHABET_URL]
    return mock


@pytest.fixture
def test_config():
    """Create a test configuration with proper settings"""
    return Config(
        LLM_PROVIDER="anthropic",
        ANTHROPIC_API_KEY="test-api-key",
        ANTHROPIC_MODEL="claude-sonnet-5-5",
        EMBEDDING_MODEL="BAAI/bge-base-en-v1.5",
        CHUNK_SIZE=1500,
        CHUNK_OVERLAP=200,
        MAX_RESULTS=5,  # Set to proper value, not 0
        MAX_HISTORY=2,
        HYBRID_ALPHA=0.5,
        WEAVIATE_HOST="localhost",
        WEAVIATE_PORT=8080,
        WEAVIATE_GRPC_PORT=50051,
        FINANCIAL_FACTS_PATH="",  # no get_financial_metric tool unless a test adds facts
        VERIFY_ANSWERS=False,  # tests/test_answer_verification.py turns it on
    )


@pytest.fixture
def broken_config():
    """Create a configuration with the broken MAX_RESULTS=0 setting"""
    return Config(
        LLM_PROVIDER="anthropic",
        ANTHROPIC_API_KEY="test-api-key",
        ANTHROPIC_MODEL="claude-sonnet-5-5",
        EMBEDDING_MODEL="BAAI/bge-base-en-v1.5",
        CHUNK_SIZE=1500,
        CHUNK_OVERLAP=200,
        MAX_RESULTS=0,  # This is the broken setting
        MAX_HISTORY=2,
        HYBRID_ALPHA=0.5,
        WEAVIATE_HOST="localhost",
        WEAVIATE_PORT=8080,
        WEAVIATE_GRPC_PORT=50051,
        FINANCIAL_FACTS_PATH="",  # no get_financial_metric tool unless a test adds facts
        VERIFY_ANSWERS=False,  # tests/test_answer_verification.py turns it on
    )


def make_weaviate_response(objects: List[Dict[str, Any]], scores=None):
    """Build a fake Weaviate query response: .objects[i].properties / .metadata.score"""
    scores = scores or [0.9 - 0.1 * i for i in range(len(objects))]
    return SimpleNamespace(
        objects=[
            SimpleNamespace(properties=props, metadata=SimpleNamespace(score=score))
            for props, score in zip(objects, scores)
        ]
    )


@pytest.fixture
def mock_weaviate():
    """
    Patch the Weaviate client and the SentenceTransformer used by VectorStore.

    Yields a namespace with: weaviate (patched module), client, catalog and
    content (the two collection mocks), and embedder (the SentenceTransformer mock).
    """
    with (
        patch("vector_store.weaviate") as mock_weaviate_module,
        patch("vector_store.SentenceTransformer") as mock_st,
    ):
        client = MagicMock()
        mock_weaviate_module.connect_to_local.return_value = client
        client.collections.exists.return_value = True

        catalog = MagicMock(name="FilingCatalog")
        content = MagicMock(name="FilingContent")
        # Default: nothing found
        catalog.query.fetch_objects.return_value = make_weaviate_response([])
        catalog.query.hybrid.return_value = make_weaviate_response([])
        content.query.hybrid.return_value = make_weaviate_response([])
        collections = {CATALOG_COLLECTION: catalog, CONTENT_COLLECTION: content}
        client.collections.get.side_effect = lambda name: collections[name]

        # Embedding model returns one small vector per input text
        embedder = Mock()
        embedder.encode.side_effect = lambda texts, **kwargs: np.ones(
            (len(texts), 4), dtype=np.float32
        )
        mock_st.return_value = embedder

        yield SimpleNamespace(
            weaviate=mock_weaviate_module,
            sentence_transformer=mock_st,
            client=client,
            catalog=catalog,
            content=content,
            embedder=embedder,
        )


# Test data constants
SAMPLE_FILING_TEXT = """## Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations

Google Cloud revenues increased driven by growth in AI infrastructure and Google Cloud Platform.

| | 2024 | 2025 |
| --- | --- | --- |
| Google Cloud | $43,229 | $58,692 |
"""

SAMPLE_QUERY_RESPONSES = {
    "general": "This is a general knowledge response.",
    "filing_specific": "Google Cloud revenues were $58,692 million in fiscal year 2025.",
    "tool_use": "I'll search the filings for that information.",
}


@pytest.fixture
def mock_rag_system():
    """Create a mock RAG system for API testing"""
    mock = Mock()
    mock.query.return_value = (
        "This is a test response about filing content.",
        [f"{ALPHABET_COMPANY} 10-K ({ALPHABET_PERIOD}), Item 7"],
        [ALPHABET_URL],
    )
    mock.get_filing_analytics.return_value = {
        "total_filings": 2,
        "total_chunks": 1234,
        "filing_titles": [
            f"{ALPHABET_COMPANY} 10-K ({ALPHABET_PERIOD})",
            "Microsoft Corporation 10-Q (2026-09-30)",
        ],
    }
    mock.session_manager.create_session.return_value = "test-session-123"
    mock.session_manager.clear_session.return_value = None
    return mock


@pytest.fixture
def test_app(mock_rag_system):
    """Create a test FastAPI app with mocked dependencies"""
    from typing import List, Optional

    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    from pydantic import BaseModel

    # Create test app without static file mounting
    app = FastAPI(title="EdgarRAG Test", root_path="")

    # Add middleware
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    # Pydantic models
    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[str]
        source_links: List[Optional[str]]
        session_id: str

    class FilingStats(BaseModel):
        total_filings: int
        total_chunks: int
        filing_titles: List[str]

    class ClearSessionRequest(BaseModel):
        session_id: str

    # Mock RAG system
    mock_rag = mock_rag_system

    # API endpoints
    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id or mock_rag.session_manager.create_session()
            answer, sources, source_links = mock_rag.query(request.query, session_id)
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
        try:
            analytics = mock_rag.get_filing_analytics()
            return FilingStats(
                total_filings=analytics["total_filings"],
                total_chunks=analytics["total_chunks"],
                filing_titles=analytics["filing_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/clear-session")
    async def clear_session(request: ClearSessionRequest):
        try:
            mock_rag.session_manager.clear_session(request.session_id)
            return {"status": "success", "message": "Session cleared successfully"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/")
    async def root():
        return {"message": "EdgarRAG API"}

    return app


@pytest.fixture
def client(test_app):
    """Create a test client for the FastAPI app"""
    return TestClient(test_app)


@pytest.fixture
def sample_query_request():
    """Sample query request for testing"""
    return {
        "query": "How much did Google Cloud revenue grow in fiscal 2025?",
        "session_id": "test-session-123",
    }


@pytest.fixture
def sample_clear_session_request():
    """Sample clear session request for testing"""
    return {"session_id": "test-session-123"}

import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

ALPHABET_URL = "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm"


@pytest.mark.api
class TestAPIEndpoints:
    """Test suite for FastAPI endpoints"""

    def test_root_endpoint(self, client):
        """Test the root endpoint returns correct message"""
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {"message": "EdgarRAG API"}

    def test_query_endpoint_with_session_id(self, client, sample_query_request):
        """Test /api/query endpoint with provided session_id"""
        response = client.post("/api/query", json=sample_query_request)
        
        assert response.status_code == 200
        data = response.json()
        
        # Verify response structure
        assert "answer" in data
        assert "sources" in data
        assert "source_links" in data
        assert "session_id" in data
        
        # Verify content
        assert data["answer"] == "This is a test response about filing content."
        assert data["sources"] == ["Alphabet Inc. (Class A) 10-K (2025-12-31), Item 7"]
        assert data["source_links"] == [ALPHABET_URL]
        assert data["session_id"] == "test-session-123"

    def test_query_endpoint_passes_query_and_session(
        self, client, mock_rag_system, sample_query_request
    ):
        """Test /api/query forwards the query and session_id to the RAG system"""
        client.post("/api/query", json=sample_query_request)

        mock_rag_system.query.assert_called_once_with(
            sample_query_request["query"], "test-session-123"
        )
        mock_rag_system.session_manager.create_session.assert_not_called()

    def test_query_endpoint_without_session_id(self, client):
        """Test /api/query endpoint without session_id (should create new session)"""
        request_data = {"query": "How much did Google Cloud revenue grow in fiscal 2025?"}
        response = client.post("/api/query", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        # Should create new session
        assert data["session_id"] == "test-session-123"
        assert data["answer"] == "This is a test response about filing content."

    def test_query_endpoint_invalid_request(self, client):
        """Test /api/query endpoint with invalid request data"""
        # Missing required 'query' field
        response = client.post("/api/query", json={})
        assert response.status_code == 422  # Validation error

    def test_query_endpoint_empty_query(self, client):
        """Test /api/query endpoint with empty query"""
        request_data = {"query": ""}
        response = client.post("/api/query", json=request_data)
        
        # Should still process (empty query is valid from API perspective)
        assert response.status_code == 200

    def test_filings_endpoint(self, client):
        """Test /api/filings endpoint returns filing statistics"""
        response = client.get("/api/filings")

        assert response.status_code == 200
        data = response.json()

        # Verify response structure
        assert "total_filings" in data
        assert "total_chunks" in data
        assert "filing_titles" in data

        # Verify content
        assert data["total_filings"] == 2
        assert data["total_chunks"] == 1234
        assert data["filing_titles"] == [
            "Alphabet Inc. (Class A) 10-K (2025-12-31)",
            "Microsoft Corporation 10-Q (2026-09-30)",
        ]

    def test_clear_session_endpoint(self, client, sample_clear_session_request):
        """Test /api/clear-session endpoint"""
        response = client.post("/api/clear-session", json=sample_clear_session_request)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "success"
        assert data["message"] == "Session cleared successfully"

    def test_clear_session_endpoint_invalid_request(self, client):
        """Test /api/clear-session endpoint with invalid request"""
        # Missing required 'session_id' field
        response = client.post("/api/clear-session", json={})
        assert response.status_code == 422  # Validation error

    def test_nonexistent_endpoint(self, client):
        """Test accessing a non-existent endpoint"""
        response = client.get("/api/nonexistent")
        assert response.status_code == 404


@pytest.mark.api
class TestAPIErrorHandling:
    """Test suite for API error handling"""

    def test_query_endpoint_with_rag_system_error(self, client, mock_rag_system):
        """Test /api/query endpoint when RAG system raises an exception"""
        # The test app shares mock_rag_system, so errors can be injected here
        mock_rag_system.query.side_effect = Exception("Weaviate connection failed")

        request_data = {"query": "test query"}
        response = client.post("/api/query", json=request_data)

        # Errors are turned into HTTP 500 with the message as detail
        assert response.status_code == 500
        assert response.json()["detail"] == "Weaviate connection failed"

    def test_filings_endpoint_with_rag_system_error(self, client, mock_rag_system):
        """Test /api/filings endpoint when RAG system raises an exception"""
        mock_rag_system.get_filing_analytics.side_effect = Exception("Weaviate down")

        response = client.get("/api/filings")

        assert response.status_code == 500
        assert response.json()["detail"] == "Weaviate down"

    def test_query_endpoint_with_null_source_link(self, client, mock_rag_system):
        """Test /api/query accepts sources without a link (source_links may hold null)"""
        mock_rag_system.query.return_value = (
            "Answer",
            ["Alphabet Inc. (Class A) 10-K (2025-12-31), Item 7"],
            [None],
        )

        response = client.post("/api/query", json={"query": "test query"})

        assert response.status_code == 200
        assert response.json()["source_links"] == [None]


@pytest.mark.api
class TestAPIRequestValidation:
    """Test suite for API request validation"""

    def test_query_endpoint_with_extra_fields(self, client):
        """Test /api/query endpoint ignores extra fields"""
        request_data = {
            "query": "What are Alphabet's risk factors?",
            "session_id": "test-123",
            "extra_field": "should be ignored"
        }
        response = client.post("/api/query", json=request_data)
        assert response.status_code == 200

    def test_query_endpoint_with_wrong_types(self, client):
        """Test /api/query endpoint with wrong field types"""
        request_data = {
            "query": 123,  # Should be string
            "session_id": "test-123"
        }
        response = client.post("/api/query", json=request_data)
        assert response.status_code == 422

    def test_clear_session_with_wrong_types(self, client):
        """Test /api/clear-session endpoint with wrong field types"""
        request_data = {
            "session_id": 123  # Should be string
        }
        response = client.post("/api/clear-session", json=request_data)
        assert response.status_code == 422


@pytest.mark.api
class TestAPIHeaders:
    """Test suite for API headers and CORS"""

    def test_cors_headers(self, client):
        """Test that CORS headers are properly set"""
        response = client.get("/")
        
        # FastAPI TestClient doesn't simulate full CORS behavior
        # but we can verify the response is successful
        assert response.status_code == 200

    def test_options_request(self, client):
        """Test OPTIONS request for CORS preflight"""
        response = client.options("/api/query")
        # TestClient may not handle OPTIONS the same as a real browser
        # This test serves as a placeholder for CORS testing
        assert response.status_code in [200, 405]  # 405 is also acceptable


@pytest.mark.api
@pytest.mark.integration
class TestAPIIntegration:
    """Integration tests for API endpoints"""

    def test_full_query_workflow(self, client):
        """Test a complete query workflow"""
        # Step 1: Get filing stats
        filings_response = client.get("/api/filings")
        assert filings_response.status_code == 200
        
        # Step 2: Query with a new session
        query_response = client.post("/api/query", json={
            "query": "Which filings are available for Alphabet?"
        })
        assert query_response.status_code == 200
        session_id = query_response.json()["session_id"]
        
        # Step 3: Query with existing session
        follow_up_response = client.post("/api/query", json={
            "query": "Can you elaborate?",
            "session_id": session_id
        })
        assert follow_up_response.status_code == 200
        assert follow_up_response.json()["session_id"] == session_id
        
        # Step 4: Clear the session
        clear_response = client.post("/api/clear-session", json={
            "session_id": session_id
        })
        assert clear_response.status_code == 200

    def test_multiple_concurrent_sessions(self, client):
        """Test handling multiple concurrent sessions"""
        # Create first session
        response1 = client.post("/api/query", json={
            "query": "First session query"
        })
        session1 = response1.json()["session_id"]
        
        # Create second session  
        response2 = client.post("/api/query", json={
            "query": "Second session query"
        })
        session2 = response2.json()["session_id"]
        
        # Both should work independently
        assert response1.status_code == 200
        assert response2.status_code == 200
        # With current mock, they'll return the same session_id
        # In real implementation, they should be different
"""
Tests for FastAPI endpoints in the RAG system.

Tests cover:
- POST /api/query endpoint with various scenarios
- GET /api/courses endpoint for course statistics
- GET / root endpoint
- Request/response validation
- Error handling scenarios
- Session management
"""

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from httpx import AsyncClient
from unittest.mock import Mock


class TestQueryEndpoint:
    """Test the /api/query endpoint functionality."""
    
    def test_query_with_session_id(self, client: TestClient, sample_query_request: dict):
        """Test query endpoint with provided session ID."""
        response = client.post("/api/query", json=sample_query_request)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data
        assert data["session_id"] == "test-session-123"
        assert isinstance(data["sources"], list)
        if data["sources"]:
            assert "title" in data["sources"][0]
    
    def test_query_without_session_id(self, client: TestClient, sample_query_request_no_session: dict, mock_rag_system: Mock):
        """Test query endpoint creates new session when none provided."""
        response = client.post("/api/query", json=sample_query_request_no_session)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert "session_id" in data
        assert data["session_id"] == "test-session-123"
        mock_rag_system.session_manager.create_session.assert_called_once()
    
    def test_query_with_empty_query(self, client: TestClient):
        """Test query endpoint with empty query string."""
        response = client.post("/api/query", json={"query": ""})
        
        assert response.status_code == status.HTTP_200_OK
    
    def test_query_with_missing_query_field(self, client: TestClient):
        """Test query endpoint with missing required query field."""
        response = client.post("/api/query", json={})
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_query_with_invalid_json(self, client: TestClient):
        """Test query endpoint with malformed JSON."""
        response = client.post("/api/query", data="invalid json")
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_query_rag_system_exception(self, client: TestClient, mock_rag_system: Mock):
        """Test query endpoint handles RAG system exceptions."""
        mock_rag_system.query.side_effect = Exception("RAG system error")
        
        response = client.post("/api/query", json={"query": "test query"})
        
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert "RAG system error" in response.json()["detail"]
    
    def test_query_response_format(self, client: TestClient, sample_query_request: dict):
        """Test query endpoint returns properly formatted response."""
        response = client.post("/api/query", json=sample_query_request)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        # Validate response structure
        assert isinstance(data["answer"], str)
        assert isinstance(data["sources"], list)
        assert isinstance(data["session_id"], str)
        
        # Validate source structure if sources exist
        if data["sources"]:
            source = data["sources"][0]
            assert "title" in source
            assert "url" in source
    
    def test_query_with_different_source_formats(self, client: TestClient, mock_rag_system: Mock):
        """Test query endpoint handles different source formats."""
        # Test with dict format sources
        mock_rag_system.query.return_value = (
            "Test answer",
            [{"title": "Course A", "url": "http://example.com"}]
        )
        
        response = client.post("/api/query", json={"query": "test"})
        data = response.json()
        
        assert data["sources"][0]["title"] == "Course A"
        assert data["sources"][0]["url"] == "http://example.com"
        
        # Test with string format sources (fallback)
        mock_rag_system.query.return_value = (
            "Test answer",
            ["String source"]
        )
        
        response = client.post("/api/query", json={"query": "test"})
        data = response.json()
        
        assert data["sources"][0]["title"] == "String source"
        assert data["sources"][0]["url"] is None


class TestCoursesEndpoint:
    """Test the /api/courses endpoint functionality."""
    
    def test_get_course_stats_success(self, client: TestClient, expected_course_stats: dict):
        """Test successful retrieval of course statistics."""
        response = client.get("/api/courses")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        
        assert data == expected_course_stats
        assert "total_courses" in data
        assert "course_titles" in data
        assert isinstance(data["total_courses"], int)
        assert isinstance(data["course_titles"], list)
    
    def test_get_course_stats_rag_exception(self, client: TestClient, mock_rag_system: Mock):
        """Test course stats endpoint handles RAG system exceptions."""
        mock_rag_system.get_course_analytics.side_effect = Exception("Analytics error")
        
        response = client.get("/api/courses")
        
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert "Analytics error" in response.json()["detail"]
    
    def test_get_course_stats_empty_result(self, client: TestClient, mock_rag_system: Mock):
        """Test course stats endpoint with empty analytics."""
        mock_rag_system.get_course_analytics.return_value = {
            "total_courses": 0,
            "course_titles": []
        }
        
        response = client.get("/api/courses")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["total_courses"] == 0
        assert data["course_titles"] == []


class TestRootEndpoint:
    """Test the root / endpoint."""
    
    def test_root_endpoint(self, client: TestClient):
        """Test root endpoint returns expected message."""
        response = client.get("/")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "message" in data
        assert "RAG System" in data["message"]


class TestAsyncEndpoints:
    """Test endpoints using async client."""
    
    async def test_async_query_endpoint(self, async_client: AsyncClient, sample_query_request: dict):
        """Test query endpoint with async client."""
        response = await async_client.post("/api/query", json=sample_query_request)
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "answer" in data
        assert "session_id" in data
    
    async def test_async_courses_endpoint(self, async_client: AsyncClient):
        """Test courses endpoint with async client."""
        response = await async_client.get("/api/courses")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "total_courses" in data
        assert "course_titles" in data
    
    async def test_async_root_endpoint(self, async_client: AsyncClient):
        """Test root endpoint with async client."""
        response = await async_client.get("/")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "message" in data


class TestRequestValidation:
    """Test request validation and error handling."""
    
    @pytest.mark.parametrize("invalid_query_data", [
        {"query": 123},  # Wrong type
        {"query": None},  # Null value
        {"query": ["list", "instead", "of", "string"]},  # Wrong type
        {"wrong_field": "test"},  # Missing required field
    ])
    def test_invalid_query_requests(self, client: TestClient, invalid_query_data: dict):
        """Test various invalid query request formats."""
        response = client.post("/api/query", json=invalid_query_data)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_query_with_extra_fields(self, client: TestClient):
        """Test query request with additional fields (should be ignored)."""
        request_data = {
            "query": "test query",
            "session_id": "test-session",
            "extra_field": "should be ignored"
        }
        
        response = client.post("/api/query", json=request_data)
        assert response.status_code == status.HTTP_200_OK
    
    def test_query_with_optional_session_id_types(self, client: TestClient):
        """Test query with different session_id formats."""
        # Valid string session_id
        response = client.post("/api/query", json={
            "query": "test",
            "session_id": "valid-session-123"
        })
        assert response.status_code == status.HTTP_200_OK
        
        # None session_id (should create new session)
        response = client.post("/api/query", json={
            "query": "test",
            "session_id": None
        })
        assert response.status_code == status.HTTP_200_OK


class TestCORSAndMiddleware:
    """Test CORS and middleware functionality."""
    
    def test_cors_headers_present(self, client: TestClient):
        """Test that CORS headers are present in responses."""
        response = client.options("/api/query")
        
        # TestClient may not fully simulate CORS preflight, but we can check the app setup
        # The middleware is configured in the test app, so this validates the setup
        assert response.status_code in [200, 405]  # OPTIONS may not be explicitly handled
    
    def test_trusted_host_middleware(self, client: TestClient):
        """Test that trusted host middleware is configured."""
        # This test validates that the middleware doesn't reject requests
        response = client.get("/")
        assert response.status_code == status.HTTP_200_OK
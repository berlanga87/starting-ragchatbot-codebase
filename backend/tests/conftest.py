"""
Test configuration and shared fixtures for the RAG system tests.

Provides:
- Test app factory for API endpoint testing
- Mock fixtures for external dependencies
- Shared test data and utilities
"""

import pytest
import sys
import os
from unittest.mock import Mock, MagicMock
from typing import AsyncGenerator, Generator

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport


@pytest.fixture
def mock_rag_system() -> Mock:
    """Mock RAG system for testing API endpoints without dependencies."""
    mock_rag = Mock()
    mock_rag.query.return_value = (
        "This is a test answer about Python programming.",
        [{"title": "Python Basics - Lesson 1", "url": None}]
    )
    mock_rag.get_course_analytics.return_value = {
        "total_courses": 3,
        "course_titles": ["Python Basics", "Data Science", "Web Development"]
    }
    mock_rag.session_manager.create_session.return_value = "test-session-123"
    mock_rag.add_course_folder.return_value = (3, 150)
    return mock_rag


@pytest.fixture
def mock_config() -> Mock:
    """Mock configuration object."""
    mock_conf = Mock()
    mock_conf.anthropic_api_key = "test-api-key"
    return mock_conf


@pytest.fixture
def test_app(mock_rag_system, mock_config) -> FastAPI:
    """
    Create a test FastAPI app without static file mounting to avoid import issues.
    
    This app isolates the API endpoints for testing without requiring the frontend
    directory structure.
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    from pydantic import BaseModel
    from typing import List, Optional
    
    # Pydantic models (copied from main app)
    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class Source(BaseModel):
        title: str
        url: Optional[str] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[Source]
        session_id: str

    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]
    
    # Create test app
    app = FastAPI(title="Course Materials RAG System - Test")
    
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
    
    # API Endpoints (copied from main app)
    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id
            if not session_id:
                session_id = mock_rag_system.session_manager.create_session()
            
            answer, sources = mock_rag_system.query(request.query, session_id)
            
            source_models = []
            for source in sources:
                if isinstance(source, dict):
                    source_models.append(Source(title=source.get("title", "Unknown"), url=source.get("url")))
                else:
                    source_models.append(Source(title=str(source), url=None))
            
            return QueryResponse(
                answer=answer,
                sources=source_models,
                session_id=session_id
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = mock_rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"]
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/")
    async def root():
        return {"message": "Course Materials RAG System API"}
    
    return app


@pytest.fixture
def client(test_app) -> Generator[TestClient, None, None]:
    """Create a test client for synchronous testing."""
    with TestClient(test_app) as test_client:
        yield test_client


@pytest.fixture
async def async_client(test_app) -> AsyncGenerator[AsyncClient, None]:
    """Create an async test client for asynchronous testing."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def sample_query_request() -> dict:
    """Sample query request data for testing."""
    return {
        "query": "What is Python programming?",
        "session_id": "test-session-123"
    }


@pytest.fixture
def sample_query_request_no_session() -> dict:
    """Sample query request without session ID."""
    return {
        "query": "Tell me about data structures"
    }


@pytest.fixture
def expected_query_response() -> dict:
    """Expected response structure for query endpoint."""
    return {
        "answer": "This is a test answer about Python programming.",
        "sources": [{"title": "Python Basics - Lesson 1", "url": None}],
        "session_id": "test-session-123"
    }


@pytest.fixture
def expected_course_stats() -> dict:
    """Expected response structure for course stats endpoint."""
    return {
        "total_courses": 3,
        "course_titles": ["Python Basics", "Data Science", "Web Development"]
    }


@pytest.fixture
def mock_anthropic_client() -> Mock:
    """Mock Anthropic client for AI generator testing."""
    mock_client = Mock()
    
    # Mock successful response
    mock_content = Mock()
    mock_content.type = "text"
    mock_content.text = "Mocked response from Claude"
    
    mock_response = Mock()
    mock_response.content = [mock_content]
    mock_response.stop_reason = "end_turn"
    
    mock_client.messages.create.return_value = mock_response
    return mock_client


@pytest.fixture
def mock_vector_store() -> Mock:
    """Mock vector store for testing without ChromaDB dependency."""
    mock_store = Mock()
    mock_store.search_similar_content.return_value = [
        {"content": "Python is a programming language", "course": "Python Basics", "lesson": "Introduction"}
    ]
    mock_store.search_courses.return_value = [
        {"course": "Python Basics", "description": "Learn Python programming"}
    ]
    return mock_store


@pytest.fixture
def mock_session_manager() -> Mock:
    """Mock session manager for conversation history testing."""
    mock_manager = Mock()
    mock_manager.create_session.return_value = "test-session-123"
    mock_manager.add_message.return_value = None
    mock_manager.get_conversation_history.return_value = ""
    return mock_manager
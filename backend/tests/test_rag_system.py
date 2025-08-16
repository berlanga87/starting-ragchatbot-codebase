"""
Tests for RAG System integration.

Tests cover:
- End-to-end query processing
- Tool registration and execution
- Session management integration
- Error propagation through the system
- Component integration flows
"""

import unittest
from unittest.mock import Mock, MagicMock, patch
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_system import RAGSystem
from models import Course, Lesson, CourseChunk


class MockConfig:
    """Mock configuration for testing"""
    def __init__(self):
        self.CHUNK_SIZE = 800
        self.CHUNK_OVERLAP = 100
        self.CHROMA_PATH = "./test_chroma"
        self.EMBEDDING_MODEL = "test-model"
        self.MAX_RESULTS = 5
        self.ANTHROPIC_API_KEY = "test-key"
        self.ANTHROPIC_MODEL = "claude-sonnet-4"
        self.MAX_HISTORY = 2


class TestRAGSystem(unittest.TestCase):
    """Test RAG System integration and end-to-end behavior"""
    
    def setUp(self):
        """Set up RAG system with mocked components"""
        self.mock_config = MockConfig()
        
        # Mock all component initializations
        with patch('rag_system.DocumentProcessor') as mock_doc_proc, \
             patch('rag_system.VectorStore') as mock_vector_store, \
             patch('rag_system.AIGenerator') as mock_ai_gen, \
             patch('rag_system.SessionManager') as mock_session_mgr:
            
            self.rag_system = RAGSystem(self.mock_config)
            
            # Store mocks for assertions
            self.mock_document_processor = self.rag_system.document_processor
            self.mock_vector_store = self.rag_system.vector_store
            self.mock_ai_generator = self.rag_system.ai_generator
            self.mock_session_manager = self.rag_system.session_manager
    
    def test_initialization_creates_all_components(self):
        """Test that RAG system initializes all required components"""
        # Verify all components were created
        self.assertIsNotNone(self.rag_system.document_processor)
        self.assertIsNotNone(self.rag_system.vector_store)
        self.assertIsNotNone(self.rag_system.ai_generator)
        self.assertIsNotNone(self.rag_system.session_manager)
        self.assertIsNotNone(self.rag_system.tool_manager)
        
        # Verify tools were registered
        self.assertIsNotNone(self.rag_system.search_tool)
        self.assertIsNotNone(self.rag_system.outline_tool)
    
    def test_query_end_to_end_success(self):
        """Test successful end-to-end query processing"""
        # Mock session manager
        self.mock_session_manager.get_conversation_history.return_value = "Previous: Hello"
        self.mock_session_manager.add_exchange.return_value = None
        
        # Mock AI generator response
        self.mock_ai_generator.generate_response.return_value = "Python is a programming language"
        
        # Mock tool manager sources
        mock_sources = [{"title": "Python Course", "url": "http://example.com"}]
        self.rag_system.tool_manager.get_last_sources = Mock(return_value=mock_sources)
        self.rag_system.tool_manager.reset_sources = Mock()
        
        # Execute query
        response, sources = self.rag_system.query("What is Python?", "session-123")
        
        # Verify response
        self.assertEqual(response, "Python is a programming language")
        self.assertEqual(sources, mock_sources)
        
        # Verify AI generator was called correctly
        self.mock_ai_generator.generate_response.assert_called_once()
        call_args = self.mock_ai_generator.generate_response.call_args
        
        # Check that query was properly formatted
        self.assertIn("What is Python?", call_args[1]["query"])
        self.assertEqual(call_args[1]["conversation_history"], "Previous: Hello")
        self.assertIsNotNone(call_args[1]["tools"])
        self.assertEqual(call_args[1]["tool_manager"], self.rag_system.tool_manager)
        
        # Verify session management
        self.mock_session_manager.get_conversation_history.assert_called_once_with("session-123")
        self.mock_session_manager.add_exchange.assert_called_once_with(
            "session-123", "What is Python?", "Python is a programming language"
        )
        
        # Verify sources were handled
        self.rag_system.tool_manager.get_last_sources.assert_called_once()
        self.rag_system.tool_manager.reset_sources.assert_called_once()
    
    def test_query_without_session(self):
        """Test query processing without session ID"""
        # Mock AI generator response
        self.mock_ai_generator.generate_response.return_value = "General answer"
        
        # Mock empty sources
        self.rag_system.tool_manager.get_last_sources = Mock(return_value=[])
        self.rag_system.tool_manager.reset_sources = Mock()
        
        # Execute query without session
        response, sources = self.rag_system.query("General question")
        
        self.assertEqual(response, "General answer")
        self.assertEqual(sources, [])
        
        # Verify AI generator was called without conversation history
        call_args = self.mock_ai_generator.generate_response.call_args
        self.assertIsNone(call_args[1]["conversation_history"])
        
        # Verify session manager was not called for history
        self.mock_session_manager.get_conversation_history.assert_not_called()
        self.mock_session_manager.add_exchange.assert_not_called()
    
    def test_query_with_ai_generator_exception(self):
        """Test error handling when AI generator fails"""
        # Mock AI generator to raise exception
        self.mock_ai_generator.generate_response.side_effect = Exception("API Error")
        
        # Query should propagate the exception
        with self.assertRaises(Exception) as context:
            self.rag_system.query("test query")
        
        self.assertIn("API Error", str(context.exception))
    
    def test_add_course_document_success(self):
        """Test adding a single course document"""
        # Mock document processor
        mock_course = Course(title="Test Course", instructor="John Doe")
        mock_chunks = [
            CourseChunk(content="Chapter 1", course_title="Test Course", chunk_index=0),
            CourseChunk(content="Chapter 2", course_title="Test Course", chunk_index=1)
        ]
        self.mock_document_processor.process_course_document.return_value = (mock_course, mock_chunks)
        
        # Mock vector store methods
        self.mock_vector_store.add_course_metadata.return_value = None
        self.mock_vector_store.add_course_content.return_value = None
        
        # Execute add document
        course, chunk_count = self.rag_system.add_course_document("/path/to/course.pdf")
        
        # Verify results
        self.assertEqual(course.title, "Test Course")
        self.assertEqual(chunk_count, 2)
        
        # Verify document processor was called
        self.mock_document_processor.process_course_document.assert_called_once_with("/path/to/course.pdf")
        
        # Verify vector store was updated
        self.mock_vector_store.add_course_metadata.assert_called_once_with(mock_course)
        self.mock_vector_store.add_course_content.assert_called_once_with(mock_chunks)
    
    def test_add_course_document_processing_error(self):
        """Test handling of document processing errors"""
        # Mock document processor to raise exception
        self.mock_document_processor.process_course_document.side_effect = Exception("File not found")
        
        # Execute add document
        course, chunk_count = self.rag_system.add_course_document("/invalid/path.pdf")
        
        # Verify error handling
        self.assertIsNone(course)
        self.assertEqual(chunk_count, 0)
    
    @patch('rag_system.os.path.exists')
    @patch('rag_system.os.listdir')
    def test_add_course_folder_success(self, mock_listdir, mock_exists):
        """Test adding all courses from a folder"""
        # Mock folder exists and has files
        mock_exists.return_value = True
        mock_listdir.return_value = ["course1.pdf", "course2.txt", "readme.md"]
        
        # Mock vector store existing courses
        self.mock_vector_store.get_existing_course_titles.return_value = ["Existing Course"]
        
        # Mock document processing for valid files only
        mock_course1 = Course(title="Course 1")
        mock_course2 = Course(title="Course 2")
        mock_chunks1 = [CourseChunk(content="Content 1", course_title="Course 1", chunk_index=0)]
        mock_chunks2 = [CourseChunk(content="Content 2", course_title="Course 2", chunk_index=0)]
        
        def mock_process_side_effect(file_path):
            if "course1.pdf" in file_path:
                return (mock_course1, mock_chunks1)
            elif "course2.txt" in file_path:
                return (mock_course2, mock_chunks2)
            else:
                raise Exception("Unsupported file type")
        
        self.mock_document_processor.process_course_document.side_effect = mock_process_side_effect
        
        # Execute add folder
        total_courses, total_chunks = self.rag_system.add_course_folder("/path/to/docs")
        
        # Verify results
        self.assertEqual(total_courses, 2)  # course1.pdf and course2.txt
        self.assertEqual(total_chunks, 2)   # One chunk each
        
        # Verify document processor was called for supported files
        self.assertEqual(self.mock_document_processor.process_course_document.call_count, 2)
    
    @patch('rag_system.os.path.exists')
    def test_add_course_folder_nonexistent(self, mock_exists):
        """Test adding courses from nonexistent folder"""
        mock_exists.return_value = False
        
        total_courses, total_chunks = self.rag_system.add_course_folder("/nonexistent/path")
        
        self.assertEqual(total_courses, 0)
        self.assertEqual(total_chunks, 0)
    
    def test_get_course_analytics(self):
        """Test course analytics retrieval"""
        # Mock vector store analytics
        self.mock_vector_store.get_course_count.return_value = 5
        self.mock_vector_store.get_existing_course_titles.return_value = ["Course A", "Course B"]
        
        analytics = self.rag_system.get_course_analytics()
        
        self.assertEqual(analytics["total_courses"], 5)
        self.assertEqual(analytics["course_titles"], ["Course A", "Course B"])
    
    def test_tool_manager_integration(self):
        """Test that tools are properly registered and accessible"""
        # Verify tool manager has expected tools
        tool_definitions = self.rag_system.tool_manager.get_tool_definitions()
        
        # Should have search and outline tools
        self.assertEqual(len(tool_definitions), 2)
        
        # Verify search tool
        search_def = next((t for t in tool_definitions if t["name"] == "search_course_content"), None)
        self.assertIsNotNone(search_def)
        self.assertIn("description", search_def)
        
        # Verify outline tool
        outline_def = next((t for t in tool_definitions if t["name"] == "get_course_outline"), None)
        self.assertIsNotNone(outline_def)
        self.assertIn("description", outline_def)
    
    def test_search_tool_vector_store_integration(self):
        """Test that search tool is properly connected to vector store"""
        # Verify search tool has reference to vector store
        self.assertEqual(self.rag_system.search_tool.store, self.mock_vector_store)
        
        # Verify outline tool has reference to vector store
        self.assertEqual(self.rag_system.outline_tool.store, self.mock_vector_store)


if __name__ == "__main__":
    unittest.main()
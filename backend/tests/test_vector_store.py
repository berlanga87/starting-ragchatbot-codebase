"""
Tests for Vector Store functionality.

Tests cover:
- Search with different MAX_RESULTS values
- Course name resolution
- Filter building logic
- SearchResults class behavior
- ChromaDB integration points
"""

import unittest
from unittest.mock import Mock, MagicMock, patch
import sys
import os
import json

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_store import VectorStore, SearchResults
from models import Course, Lesson, CourseChunk


class TestSearchResults(unittest.TestCase):
    """Test SearchResults data class"""
    
    def test_from_chroma_with_valid_data(self):
        """Test creating SearchResults from ChromaDB response"""
        chroma_response = {
            'documents': [['Doc 1', 'Doc 2']],
            'metadatas': [[{'course': 'Python'}, {'course': 'Java'}]],
            'distances': [[0.1, 0.2]]
        }
        
        results = SearchResults.from_chroma(chroma_response)
        
        self.assertEqual(results.documents, ['Doc 1', 'Doc 2'])
        self.assertEqual(results.metadata, [{'course': 'Python'}, {'course': 'Java'}])
        self.assertEqual(results.distances, [0.1, 0.2])
        self.assertIsNone(results.error)
    
    def test_from_chroma_with_empty_data(self):
        """Test creating SearchResults from empty ChromaDB response"""
        chroma_response = {
            'documents': [],
            'metadatas': [],
            'distances': []
        }
        
        results = SearchResults.from_chroma(chroma_response)
        
        self.assertEqual(results.documents, [])
        self.assertEqual(results.metadata, [])
        self.assertEqual(results.distances, [])
        self.assertTrue(results.is_empty())
    
    def test_empty_with_error(self):
        """Test creating empty SearchResults with error message"""
        error_msg = "Database connection failed"
        results = SearchResults.empty(error_msg)
        
        self.assertEqual(results.documents, [])
        self.assertEqual(results.metadata, [])
        self.assertEqual(results.distances, [])
        self.assertEqual(results.error, error_msg)
        self.assertTrue(results.is_empty())
    
    def test_is_empty_method(self):
        """Test is_empty method behavior"""
        # Empty results
        empty_results = SearchResults([], [], [])
        self.assertTrue(empty_results.is_empty())
        
        # Non-empty results
        non_empty_results = SearchResults(['Doc'], [{}], [0.1])
        self.assertFalse(non_empty_results.is_empty())


class TestVectorStore(unittest.TestCase):
    """Test VectorStore functionality"""
    
    def setUp(self):
        """Set up VectorStore with mocked ChromaDB"""
        with patch('vector_store.chromadb.PersistentClient') as mock_client_class, \
             patch('vector_store.chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction'):
            
            self.mock_client = Mock()
            mock_client_class.return_value = self.mock_client
            
            # Mock collections
            self.mock_catalog_collection = Mock()
            self.mock_content_collection = Mock()
            self.mock_client.get_or_create_collection.side_effect = [
                self.mock_catalog_collection, 
                self.mock_content_collection
            ]
            
            self.vector_store = VectorStore("./test_chroma", "test-model", max_results=5)
    
    def test_initialization(self):
        """Test VectorStore initialization"""
        self.assertEqual(self.vector_store.max_results, 5)
        self.assertEqual(self.mock_client.get_or_create_collection.call_count, 2)
        
        # Verify collection names
        calls = self.mock_client.get_or_create_collection.call_args_list
        collection_names = [call[1]['name'] for call in calls]
        self.assertIn('course_catalog', collection_names)
        self.assertIn('course_content', collection_names)
    
    def test_search_successful_with_results(self):
        """Test successful search with results"""
        # Mock ChromaDB query response
        mock_chroma_response = {
            'documents': [['Python is a programming language', 'Functions in Python']],
            'metadatas': [[{'course_title': 'Python Basics', 'lesson_number': 1}, 
                          {'course_title': 'Python Basics', 'lesson_number': 2}]],
            'distances': [[0.1, 0.2]]
        }
        self.mock_content_collection.query.return_value = mock_chroma_response
        
        # Execute search
        results = self.vector_store.search("Python functions")
        
        # Verify results
        self.assertFalse(results.is_empty())
        self.assertEqual(len(results.documents), 2)
        self.assertEqual(results.documents[0], 'Python is a programming language')
        self.assertIsNone(results.error)
        
        # Verify ChromaDB was called correctly
        self.mock_content_collection.query.assert_called_once_with(
            query_texts=["Python functions"],
            n_results=5,  # max_results
            where=None    # no filters
        )
    
    def test_search_with_max_results_zero(self):
        """Test search behavior when max_results is 0"""
        # Create vector store with max_results=0 (the bug scenario)
        with patch('vector_store.chromadb.PersistentClient') as mock_client_class, \
             patch('vector_store.chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction'):
            
            mock_client = Mock()
            mock_client_class.return_value = mock_client
            
            mock_catalog = Mock()
            mock_content = Mock()
            mock_client.get_or_create_collection.side_effect = [mock_catalog, mock_content]
            
            vector_store = VectorStore("./test", "test-model", max_results=0)
            
            # Mock empty response (what ChromaDB returns for n_results=0)
            mock_content.query.return_value = {
                'documents': [[]],
                'metadatas': [[]],
                'distances': [[]]
            }
            
            results = vector_store.search("test query")
            
            # Should return empty results due to max_results=0
            self.assertTrue(results.is_empty())
            
            # Verify ChromaDB was called with n_results=0
            mock_content.query.assert_called_once_with(
                query_texts=["test query"],
                n_results=0,
                where=None
            )
    
    def test_search_with_course_name_resolution(self):
        """Test search with course name that needs resolution"""
        # Mock course name resolution
        self.vector_store._resolve_course_name = Mock(return_value="Full Python Course Title")
        
        # Mock successful search
        mock_response = {
            'documents': [['Course content']],
            'metadatas': [[{'course_title': 'Full Python Course Title'}]],
            'distances': [[0.1]]
        }
        self.mock_content_collection.query.return_value = mock_response
        
        results = self.vector_store.search("Python basics", course_name="Python")
        
        # Verify course name resolution was called
        self.vector_store._resolve_course_name.assert_called_once_with("Python")
        
        # Verify search used resolved course name in filter
        call_args = self.mock_content_collection.query.call_args
        expected_filter = {"course_title": "Full Python Course Title"}
        self.assertEqual(call_args[1]["where"], expected_filter)
    
    def test_search_with_unresolved_course_name(self):
        """Test search when course name cannot be resolved"""
        # Mock failed course name resolution
        self.vector_store._resolve_course_name = Mock(return_value=None)
        
        results = self.vector_store.search("test query", course_name="NonexistentCourse")
        
        # Should return error
        self.assertTrue(results.is_empty())
        self.assertIn("No course found matching 'NonexistentCourse'", results.error)
        
        # ChromaDB should not be called
        self.mock_content_collection.query.assert_not_called()
    
    def test_search_with_course_and_lesson_filters(self):
        """Test search with both course name and lesson number filters"""
        self.vector_store._resolve_course_name = Mock(return_value="Python Basics")
        
        mock_response = {
            'documents': [['Lesson 3 content']],
            'metadatas': [[{'course_title': 'Python Basics', 'lesson_number': 3}]],
            'distances': [[0.1]]
        }
        self.mock_content_collection.query.return_value = mock_response
        
        results = self.vector_store.search("functions", course_name="Python", lesson_number=3)
        
        # Verify filter was built correctly
        call_args = self.mock_content_collection.query.call_args
        expected_filter = {
            "$and": [
                {"course_title": "Python Basics"},
                {"lesson_number": 3}
            ]
        }
        self.assertEqual(call_args[1]["where"], expected_filter)
    
    def test_search_with_chromadb_exception(self):
        """Test search error handling when ChromaDB raises exception"""
        self.mock_content_collection.query.side_effect = Exception("Database error")
        
        results = self.vector_store.search("test query")
        
        self.assertTrue(results.is_empty())
        self.assertIn("Search error: Database error", results.error)
    
    def test_build_filter_no_filters(self):
        """Test _build_filter with no parameters"""
        filter_dict = self.vector_store._build_filter(None, None)
        self.assertIsNone(filter_dict)
    
    def test_build_filter_course_only(self):
        """Test _build_filter with only course title"""
        filter_dict = self.vector_store._build_filter("Python Basics", None)
        expected = {"course_title": "Python Basics"}
        self.assertEqual(filter_dict, expected)
    
    def test_build_filter_lesson_only(self):
        """Test _build_filter with only lesson number"""
        filter_dict = self.vector_store._build_filter(None, 5)
        expected = {"lesson_number": 5}
        self.assertEqual(filter_dict, expected)
    
    def test_build_filter_both_parameters(self):
        """Test _build_filter with both course and lesson"""
        filter_dict = self.vector_store._build_filter("Python Basics", 3)
        expected = {
            "$and": [
                {"course_title": "Python Basics"},
                {"lesson_number": 3}
            ]
        }
        self.assertEqual(filter_dict, expected)
    
    def test_resolve_course_name_successful(self):
        """Test successful course name resolution"""
        # Mock catalog query response
        mock_response = {
            'documents': [['Python Programming Course']],
            'metadatas': [[{'title': 'Complete Python Programming Course'}]]
        }
        self.mock_catalog_collection.query.return_value = mock_response
        
        resolved = self.vector_store._resolve_course_name("Python")
        
        self.assertEqual(resolved, "Complete Python Programming Course")
        
        # Verify catalog was queried
        self.mock_catalog_collection.query.assert_called_once_with(
            query_texts=["Python"],
            n_results=1
        )
    
    def test_resolve_course_name_no_results(self):
        """Test course name resolution when no matches found"""
        # Mock empty response
        mock_response = {
            'documents': [[]],
            'metadatas': [[]]
        }
        self.mock_catalog_collection.query.return_value = mock_response
        
        resolved = self.vector_store._resolve_course_name("NonexistentCourse")
        
        self.assertIsNone(resolved)
    
    def test_resolve_course_name_with_exception(self):
        """Test course name resolution error handling"""
        self.mock_catalog_collection.query.side_effect = Exception("Catalog error")
        
        resolved = self.vector_store._resolve_course_name("Python")
        
        self.assertIsNone(resolved)
    
    def test_add_course_metadata(self):
        """Test adding course metadata to catalog"""
        # Create test course
        lessons = [
            Lesson(lesson_number=1, title="Introduction", lesson_link="http://lesson1.com"),
            Lesson(lesson_number=2, title="Basics", lesson_link="http://lesson2.com")
        ]
        course = Course(
            title="Python Basics",
            instructor="John Doe", 
            course_link="http://course.com",
            lessons=lessons
        )
        
        # Execute add
        self.vector_store.add_course_metadata(course)
        
        # Verify catalog collection was called
        self.mock_catalog_collection.add.assert_called_once()
        
        # Verify call parameters
        call_args = self.mock_catalog_collection.add.call_args
        self.assertEqual(call_args[1]['documents'], ['Python Basics'])
        self.assertEqual(call_args[1]['ids'], ['Python Basics'])
        
        # Verify metadata structure
        metadata = call_args[1]['metadatas'][0]
        self.assertEqual(metadata['title'], 'Python Basics')
        self.assertEqual(metadata['instructor'], 'John Doe')
        self.assertEqual(metadata['course_link'], 'http://course.com')
        self.assertEqual(metadata['lesson_count'], 2)
        
        # Verify lessons JSON
        lessons_data = json.loads(metadata['lessons_json'])
        self.assertEqual(len(lessons_data), 2)
        self.assertEqual(lessons_data[0]['lesson_number'], 1)
        self.assertEqual(lessons_data[0]['lesson_title'], 'Introduction')
    
    def test_add_course_content(self):
        """Test adding course content chunks"""
        chunks = [
            CourseChunk(content="Chapter 1 content", course_title="Python Basics", 
                       lesson_number=1, chunk_index=0),
            CourseChunk(content="Chapter 2 content", course_title="Python Basics",
                       lesson_number=2, chunk_index=1)
        ]
        
        self.vector_store.add_course_content(chunks)
        
        # Verify content collection was called
        self.mock_content_collection.add.assert_called_once()
        
        # Verify call parameters
        call_args = self.mock_content_collection.add.call_args
        expected_docs = ["Chapter 1 content", "Chapter 2 content"]
        self.assertEqual(call_args[1]['documents'], expected_docs)
        
        expected_ids = ["Python_Basics_0", "Python_Basics_1"]
        self.assertEqual(call_args[1]['ids'], expected_ids)
        
        # Verify metadata
        metadatas = call_args[1]['metadatas']
        self.assertEqual(len(metadatas), 2)
        self.assertEqual(metadatas[0]['course_title'], 'Python Basics')
        self.assertEqual(metadatas[0]['lesson_number'], 1)
        self.assertEqual(metadatas[0]['chunk_index'], 0)
    
    def test_add_course_content_empty_list(self):
        """Test adding empty course content list"""
        self.vector_store.add_course_content([])
        
        # Should not call ChromaDB
        self.mock_content_collection.add.assert_not_called()


if __name__ == "__main__":
    unittest.main()
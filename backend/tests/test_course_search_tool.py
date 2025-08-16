"""
Tests for CourseSearchTool functionality.

Tests cover:
- execute() method behavior with various inputs
- Search result formatting
- Error handling from VectorStore
- Source metadata handling
"""

import unittest
from unittest.mock import Mock, MagicMock
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search_tools import CourseSearchTool
from vector_store import SearchResults


class TestCourseSearchTool(unittest.TestCase):
    """Test CourseSearchTool execute method and result formatting"""
    
    def setUp(self):
        """Set up mock vector store for each test"""
        self.mock_vector_store = Mock()
        self.search_tool = CourseSearchTool(self.mock_vector_store)
    
    def test_execute_successful_search(self):
        """Test execute with successful search results"""
        # Mock successful search results
        mock_results = SearchResults(
            documents=["This is lesson content about Python", "More content about data structures"],
            metadata=[
                {"course_title": "Python Basics", "lesson_number": 1},
                {"course_title": "Python Basics", "lesson_number": 2}
            ],
            distances=[0.1, 0.2]
        )
        self.mock_vector_store.search.return_value = mock_results
        self.mock_vector_store.get_lesson_link.return_value = "http://example.com/lesson1"
        self.mock_vector_store.get_course_link.return_value = "http://example.com/course"
        
        # Execute search
        result = self.search_tool.execute("Python basics", "Python Basics", 1)
        
        # Verify vector store was called correctly
        self.mock_vector_store.search.assert_called_once_with(
            query="Python basics",
            course_name="Python Basics", 
            lesson_number=1
        )
        
        # Verify result formatting
        self.assertIn("[Python Basics - Lesson 1]", result)
        self.assertIn("This is lesson content about Python", result)
        self.assertIn("[Python Basics - Lesson 2]", result) 
        self.assertIn("More content about data structures", result)
        
        # Verify sources were stored
        self.assertEqual(len(self.search_tool.last_sources), 2)
        self.assertEqual(self.search_tool.last_sources[0]["title"], "Python Basics - Lesson 1")
        self.assertEqual(self.search_tool.last_sources[0]["url"], "http://example.com/lesson1")
    
    def test_execute_with_error_from_vector_store(self):
        """Test execute when vector store returns an error"""
        mock_results = SearchResults.empty("Database connection failed")
        self.mock_vector_store.search.return_value = mock_results
        
        result = self.search_tool.execute("test query")
        
        self.assertEqual(result, "Database connection failed")
        self.assertEqual(len(self.search_tool.last_sources), 0)
    
    def test_execute_with_empty_results(self):
        """Test execute when no results are found"""
        mock_results = SearchResults(documents=[], metadata=[], distances=[])
        self.mock_vector_store.search.return_value = mock_results
        
        result = self.search_tool.execute("nonexistent topic", "Python Basics", 5)
        
        expected = "No relevant content found in course 'Python Basics' in lesson 5."
        self.assertEqual(result, expected)
        self.assertEqual(len(self.search_tool.last_sources), 0)
    
    def test_execute_query_only(self):
        """Test execute with just a query, no course or lesson filters"""
        mock_results = SearchResults(
            documents=["Generic content"],
            metadata=[{"course_title": "Any Course", "lesson_number": None}],
            distances=[0.3]
        )
        self.mock_vector_store.search.return_value = mock_results
        self.mock_vector_store.get_lesson_link.return_value = None
        self.mock_vector_store.get_course_link.return_value = "http://example.com/anycourse"
        
        result = self.search_tool.execute("test query")
        
        self.mock_vector_store.search.assert_called_once_with(
            query="test query",
            course_name=None,
            lesson_number=None
        )
        
        self.assertIn("[Any Course]", result)
        self.assertIn("Generic content", result)
        
        # Verify source without lesson number
        self.assertEqual(self.search_tool.last_sources[0]["title"], "Any Course")
        self.assertEqual(self.search_tool.last_sources[0]["url"], "http://example.com/anycourse")
    
    def test_execute_course_filter_only(self):
        """Test execute with only course name filter"""
        mock_results = SearchResults.empty("")
        self.mock_vector_store.search.return_value = mock_results
        
        result = self.search_tool.execute("test query", "Python Basics")
        
        expected = "No relevant content found in course 'Python Basics'."
        self.assertEqual(result, expected)
    
    def test_execute_lesson_filter_only(self):
        """Test execute with only lesson number filter"""  
        mock_results = SearchResults.empty("")
        self.mock_vector_store.search.return_value = mock_results
        
        result = self.search_tool.execute("test query", lesson_number=3)
        
        expected = "No relevant content found in lesson 3."
        self.assertEqual(result, expected)
    
    def test_format_results_with_missing_metadata(self):
        """Test result formatting when metadata is incomplete"""
        mock_results = SearchResults(
            documents=["Content without full metadata"],
            metadata=[{"course_title": "Unknown Course"}],  # Missing lesson_number
            distances=[0.1]
        )
        self.mock_vector_store.search.return_value = mock_results
        self.mock_vector_store.get_lesson_link.return_value = None
        self.mock_vector_store.get_course_link.return_value = None
        
        result = self.search_tool.execute("test")
        
        self.assertIn("[Unknown Course]", result)  # No lesson number in header
        self.assertIn("Content without full metadata", result)
        
        # Verify source handling with missing URL
        self.assertEqual(self.search_tool.last_sources[0]["title"], "Unknown Course")
        self.assertIsNone(self.search_tool.last_sources[0]["url"])
    
    def test_format_results_with_unknown_course(self):
        """Test result formatting when course_title is missing from metadata"""
        mock_results = SearchResults(
            documents=["Content with missing course title"],
            metadata=[{"lesson_number": 1}],  # Missing course_title
            distances=[0.1]
        )
        self.mock_vector_store.search.return_value = mock_results
        self.mock_vector_store.get_lesson_link.return_value = None
        self.mock_vector_store.get_course_link.return_value = None
        
        result = self.search_tool.execute("test")
        
        self.assertIn("[unknown - Lesson 1]", result)
        self.assertIn("Content with missing course title", result)
    
    def test_tool_definition_structure(self):
        """Test that tool definition has correct structure for Anthropic API"""
        tool_def = self.search_tool.get_tool_definition()
        
        # Check required top-level keys
        self.assertIn("name", tool_def)
        self.assertIn("description", tool_def) 
        self.assertIn("input_schema", tool_def)
        
        # Check tool name
        self.assertEqual(tool_def["name"], "search_course_content")
        
        # Check input schema structure
        schema = tool_def["input_schema"]
        self.assertEqual(schema["type"], "object")
        self.assertIn("properties", schema)
        self.assertIn("required", schema)
        
        # Check required parameters
        self.assertEqual(schema["required"], ["query"])
        
        # Check all expected properties exist
        props = schema["properties"]
        self.assertIn("query", props)
        self.assertIn("course_name", props)
        self.assertIn("lesson_number", props)
        
        # Check property types
        self.assertEqual(props["query"]["type"], "string")
        self.assertEqual(props["course_name"]["type"], "string")
        self.assertEqual(props["lesson_number"]["type"], "integer")


if __name__ == "__main__":
    unittest.main()
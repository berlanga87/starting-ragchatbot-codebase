"""
Tests for AIGenerator functionality.

Tests cover:
- Direct response generation
- Tool execution flow
- Error handling for malformed API responses
- Conversation history handling
- Edge cases that cause IndexError
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_generator import AIGenerator


class MockContentBlock:
    """Mock for Anthropic API content blocks"""

    def __init__(
        self, block_type, text=None, name=None, input_data=None, block_id=None
    ):
        self.type = block_type
        self.text = text
        self.name = name
        self.input = input_data or {}
        self.id = block_id or "test-id"


class MockResponse:
    """Mock for Anthropic API responses"""

    def __init__(self, content, stop_reason="end_turn"):
        self.content = content
        self.stop_reason = stop_reason


class TestAIGenerator(unittest.TestCase):
    """Test AIGenerator response generation and tool execution"""

    def setUp(self):
        """Set up AIGenerator with mock client"""
        with patch("ai_generator.anthropic.Anthropic"):
            self.ai_generator = AIGenerator("test-api-key", "claude-sonnet-4-20250514")
            self.mock_client = Mock()
            self.ai_generator.client = self.mock_client

    def test_generate_response_direct_answer(self):
        """Test direct response without tool usage"""
        # Mock successful API response
        content_block = MockContentBlock("text", text="This is a direct answer")
        mock_response = MockResponse([content_block])
        self.mock_client.messages.create.return_value = mock_response

        result = self.ai_generator.generate_response("What is Python?")

        self.assertEqual(result, "This is a direct answer")
        self.mock_client.messages.create.assert_called_once()

        # Verify API call parameters
        call_args = self.mock_client.messages.create.call_args
        self.assertEqual(call_args[1]["model"], "claude-sonnet-4-20250514")
        self.assertEqual(call_args[1]["temperature"], 0)
        self.assertEqual(call_args[1]["messages"][0]["content"], "What is Python?")

    def test_generate_response_with_conversation_history(self):
        """Test response generation with conversation context"""
        content_block = MockContentBlock(
            "text", text="Building on our previous discussion..."
        )
        mock_response = MockResponse([content_block])
        self.mock_client.messages.create.return_value = mock_response

        history = "User: Tell me about functions\nAssistant: Functions are reusable blocks of code"
        result = self.ai_generator.generate_response(
            "Tell me more", conversation_history=history
        )

        self.assertEqual(result, "Building on our previous discussion...")

        # Verify conversation history was included in system message
        call_args = self.mock_client.messages.create.call_args
        system_content = call_args[1]["system"]
        self.assertIn("Previous conversation:", system_content)
        self.assertIn("Tell me about functions", system_content)

    def test_generate_response_with_tools_no_tool_use(self):
        """Test response generation with tools available but not used"""
        content_block = MockContentBlock("text", text="I can answer this without tools")
        mock_response = MockResponse([content_block])
        self.mock_client.messages.create.return_value = mock_response

        mock_tools = [{"name": "search_tool", "description": "Search content"}]
        result = self.ai_generator.generate_response(
            "General question", tools=mock_tools
        )

        self.assertEqual(result, "I can answer this without tools")

        # Verify tools were included in API call
        call_args = self.mock_client.messages.create.call_args
        self.assertEqual(call_args[1]["tools"], mock_tools)
        self.assertEqual(call_args[1]["tool_choice"]["type"], "auto")

    def test_generate_response_with_tool_execution(self):
        """Test successful tool execution flow"""
        # Mock initial tool use response
        tool_use_block = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "Python basics"},
            block_id="tool-123",
        )
        initial_response = MockResponse([tool_use_block], stop_reason="tool_use")

        # Mock final response after tool execution
        final_content_block = MockContentBlock(
            "text", text="Based on the search results..."
        )
        final_response = MockResponse([final_content_block])

        self.mock_client.messages.create.side_effect = [
            initial_response,
            final_response,
        ]

        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = (
            "Search results: Python is a programming language"
        )

        mock_tools = [{"name": "search_tool"}]
        result = self.ai_generator.generate_response(
            "Tell me about Python", tools=mock_tools, tool_manager=mock_tool_manager
        )

        self.assertEqual(result, "Based on the search results...")

        # Verify tool was executed
        mock_tool_manager.execute_tool.assert_called_once_with(
            "search_tool", query="Python basics"
        )

        # Verify two API calls were made (initial + round 2 with tools)
        self.assertEqual(self.mock_client.messages.create.call_count, 2)

        # In new implementation, since final_response has no tool use, it terminates early
        # and the second call includes tools but gets text response that ends the flow
        first_call_args = self.mock_client.messages.create.call_args_list[0]
        second_call_args = self.mock_client.messages.create.call_args_list[1]
        self.assertIn("tools", first_call_args[1])
        self.assertIn("tools", second_call_args[1])  # Tools still available in round 2

    def test_tool_execution_with_empty_content_list(self):
        """Test graceful handling of empty content list in final response"""
        # Mock initial tool use response
        tool_use_block = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "test"},
            block_id="tool-123",
        )
        initial_response = MockResponse([tool_use_block], stop_reason="tool_use")

        # Mock final response with empty content list
        final_response = MockResponse([])  # Empty content list

        self.mock_client.messages.create.side_effect = [
            initial_response,
            final_response,
        ]

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result"

        # Should gracefully handle empty content and return user-friendly message
        result = self.ai_generator.generate_response(
            "test query",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager,
        )

        # Verify graceful error message
        self.assertEqual(
            result, "Sorry, I couldn't process your request. Please try again."
        )

    def test_tool_execution_with_non_text_content(self):
        """Test graceful handling of non-text content in final response"""
        # Mock initial tool use response
        tool_use_block = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "test"},
            block_id="tool-123",
        )
        initial_response = MockResponse([tool_use_block], stop_reason="tool_use")

        # Mock final response with non-text content
        non_text_block = MockContentBlock("image")  # No text attribute
        final_response = MockResponse([non_text_block])

        self.mock_client.messages.create.side_effect = [
            initial_response,
            final_response,
        ]

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result"

        # Should gracefully handle non-text content and return user-friendly message
        result = self.ai_generator.generate_response(
            "test query",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager,
        )

        # Verify graceful fallback message
        self.assertEqual(
            result, "Sorry, I received an unexpected response format. Please try again."
        )

    def test_tool_execution_multiple_tools(self):
        """Test execution of multiple tools in one response"""
        # Mock initial response with multiple tool uses
        tool_use_1 = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "Python"},
            block_id="tool-1",
        )
        tool_use_2 = MockContentBlock(
            "tool_use",
            name="outline_tool",
            input_data={"course": "Python Basics"},
            block_id="tool-2",
        )
        initial_response = MockResponse(
            [tool_use_1, tool_use_2], stop_reason="tool_use"
        )

        # Mock final response
        final_content_block = MockContentBlock(
            "text", text="Combined results from both tools"
        )
        final_response = MockResponse([final_content_block])

        self.mock_client.messages.create.side_effect = [
            initial_response,
            final_response,
        ]

        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = ["Search result", "Outline result"]

        result = self.ai_generator.generate_response(
            "Tell me about Python course",
            tools=[{"name": "search_tool"}, {"name": "outline_tool"}],
            tool_manager=mock_tool_manager,
        )

        self.assertEqual(result, "Combined results from both tools")
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 2)

    def test_api_exception_handling(self):
        """Test handling of API exceptions"""
        self.mock_client.messages.create.side_effect = Exception("API Error")

        with self.assertRaises(Exception):
            self.ai_generator.generate_response("test query")

    def test_tool_execution_with_api_exception_on_final_call(self):
        """Test exception during API call in sequential execution"""
        # Mock successful initial response
        tool_use_block = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "test"},
            block_id="tool-123",
        )
        initial_response = MockResponse([tool_use_block], stop_reason="tool_use")

        # Mock exception on next API call
        self.mock_client.messages.create.side_effect = [
            initial_response,
            Exception("API error"),
        ]

        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result"

        # New behavior: exceptions are caught and return graceful error message
        result = self.ai_generator.generate_response(
            "test query",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager,
        )

        # Should return graceful error message instead of raising exception
        self.assertEqual(
            result, "Sorry, I couldn't process your request. Please try again."
        )

    def test_system_prompt_structure(self):
        """Test that system prompt contains expected instructions"""
        system_prompt = self.ai_generator.SYSTEM_PROMPT

        # Check key instruction components
        self.assertIn("Content Search Tool", system_prompt)
        self.assertIn("Course Outline Tool", system_prompt)
        self.assertIn("Use multiple tool calls as needed", system_prompt)
        self.assertIn("Brief, Concise and focused", system_prompt)

    def test_base_parameters_setup(self):
        """Test that base API parameters are correctly configured"""
        self.assertEqual(
            self.ai_generator.base_params["model"], "claude-sonnet-4-20250514"
        )
        self.assertEqual(self.ai_generator.base_params["temperature"], 0)
        self.assertEqual(self.ai_generator.base_params["max_tokens"], 800)

    def test_sequential_tool_calling_two_rounds(self):
        """Test sequential tool calling across two rounds"""
        # Mock first tool use response
        first_tool_use = MockContentBlock(
            "tool_use",
            name="get_course_outline",
            input_data={"course_title": "MCP"},
            block_id="tool-1",
        )
        first_response = MockResponse([first_tool_use], stop_reason="tool_use")

        # Mock second tool use response (after first tool results)
        second_tool_use = MockContentBlock(
            "tool_use",
            name="search_course_content",
            input_data={"query": "WebSocket implementation"},
            block_id="tool-2",
        )
        second_response = MockResponse([second_tool_use], stop_reason="tool_use")

        # Mock final text response
        final_content = MockContentBlock(
            "text", text="Found related courses on WebSocket implementation"
        )
        final_response = MockResponse([final_content])

        self.mock_client.messages.create.side_effect = [
            first_response,
            second_response,
            final_response,
        ]

        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = [
            "Course outline: Lesson 4 - WebSocket implementation",  # First tool result
            "Search results: Course Y covers WebSocket implementation",  # Second tool result
        ]

        result = self.ai_generator.generate_response(
            "Find courses that discuss the same topic as lesson 4 of course MCP",
            tools=[{"name": "get_course_outline"}, {"name": "search_course_content"}],
            tool_manager=mock_tool_manager,
        )

        self.assertEqual(result, "Found related courses on WebSocket implementation")

        # Verify both tools were executed
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 2)
        mock_tool_manager.execute_tool.assert_any_call(
            "get_course_outline", course_title="MCP"
        )
        mock_tool_manager.execute_tool.assert_any_call(
            "search_course_content", query="WebSocket implementation"
        )

        # Verify three API calls were made (first tool → second tool → final response)
        self.assertEqual(self.mock_client.messages.create.call_count, 3)

    def test_sequential_tool_calling_early_termination(self):
        """Test that sequential tool calling terminates early when AI doesn't need more tools"""
        # Mock first tool use response
        first_tool_use = MockContentBlock(
            "tool_use",
            name="search_course_content",
            input_data={"query": "Python basics"},
            block_id="tool-1",
        )
        first_response = MockResponse([first_tool_use], stop_reason="tool_use")

        # Mock second response with direct answer (no more tools)
        second_content = MockContentBlock(
            "text", text="Python is a programming language with clear syntax"
        )
        second_response = MockResponse([second_content])

        self.mock_client.messages.create.side_effect = [first_response, second_response]

        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Python course content found"

        result = self.ai_generator.generate_response(
            "What is Python?",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager,
        )

        self.assertEqual(result, "Python is a programming language with clear syntax")

        # Verify only one tool was executed
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 1)

        # Verify two API calls were made (first tool → final response)
        self.assertEqual(self.mock_client.messages.create.call_count, 2)

    def test_tool_execution_error_handling(self):
        """Test graceful handling of tool execution errors"""
        # Mock tool use response
        tool_use_block = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "test"},
            block_id="tool-123",
        )
        initial_response = MockResponse([tool_use_block], stop_reason="tool_use")

        self.mock_client.messages.create.return_value = initial_response

        # Mock tool manager that raises exception
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = Exception("Tool execution failed")

        result = self.ai_generator.generate_response(
            "test query",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager,
        )

        # Should return graceful error message
        self.assertEqual(
            result, "Sorry, I encountered an error while searching. Please try again."
        )

        # Verify only one API call was made (no follow-up after tool error)
        self.assertEqual(self.mock_client.messages.create.call_count, 1)

    def test_max_rounds_reached(self):
        """Test that execution stops after maximum rounds"""
        # Mock first tool use response
        first_tool_use = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "first search"},
            block_id="tool-1",
        )
        first_response = MockResponse([first_tool_use], stop_reason="tool_use")

        # Mock second tool use response (round 2)
        second_tool_use = MockContentBlock(
            "tool_use",
            name="search_tool",
            input_data={"query": "second search"},
            block_id="tool-2",
        )
        second_response = MockResponse([second_tool_use], stop_reason="tool_use")

        # Mock final response (forced after max rounds)
        final_content = MockContentBlock("text", text="Final response after max rounds")
        final_response = MockResponse([final_content])

        self.mock_client.messages.create.side_effect = [
            first_response,
            second_response,
            final_response,
        ]

        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = ["First result", "Second result"]

        result = self.ai_generator.generate_response(
            "Complex query needing multiple searches",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager,
        )

        self.assertEqual(result, "Final response after max rounds")

        # Verify both tools were executed (2 rounds)
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 2)

        # Verify three API calls were made (2 tool rounds + final without tools)
        self.assertEqual(self.mock_client.messages.create.call_count, 3)


if __name__ == "__main__":
    unittest.main()

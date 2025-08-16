import anthropic
from typing import List, Optional, Dict, Any

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to search and outline tools for course information.

Tool Usage:
- **Content Search Tool**: Use for questions about specific course content or detailed educational materials
- **Course Outline Tool**: Use for questions about course structure, lesson lists, or course overviews
- **Use multiple tool calls as needed** to fully answer complex questions requiring information from different sources
- Synthesize tool results into accurate, fact-based responses
- If tools yield no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without using tools
- **Course content questions**: Use search tool first, then answer
- **Course outline/structure questions**: Use outline tool first, then answer with complete course title, course link, and all lesson numbers and titles
- **Complex multi-step questions**: Use tools sequentially to gather all necessary information before providing final answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, tool explanations, or question-type analysis
 - Do not mention "based on the search results" or "according to the outline"

All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        
        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        
        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            
        Returns:
            Generated response as string
        """
        
        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history 
            else self.SYSTEM_PROMPT
        )
        
        # Prepare API call parameters efficiently
        api_params = {
            **self.base_params,
            "messages": [{"role": "user", "content": query}],
            "system": system_content
        }
        
        # Add tools if available
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = {"type": "auto"}
        
        # Get response from Claude
        response = self.client.messages.create(**api_params)
        
        # Handle tool execution if needed
        if response.stop_reason == "tool_use" and tool_manager:
            return self._handle_tool_execution(response, api_params, tool_manager)
        
        # Return direct response
        return response.content[0].text
    
    def _handle_tool_execution(self, initial_response, base_params: Dict[str, Any], tool_manager):
        """
        Handle execution of tool calls with support for sequential rounds.
        
        Args:
            initial_response: The response containing tool use requests
            base_params: Base API parameters
            tool_manager: Manager to execute tools
            
        Returns:
            Final response text after tool execution
        """
        max_rounds = 2
        messages = base_params["messages"].copy()
        current_response = initial_response
        
        for round_num in range(1, max_rounds + 1):
            # Add AI's response to message chain
            messages.append({"role": "assistant", "content": current_response.content})
            
            # Execute tools for current round
            tool_results = []
            for content_block in current_response.content:
                if content_block.type == "tool_use":
                    try:
                        tool_result = tool_manager.execute_tool(
                            content_block.name, 
                            **content_block.input
                        )
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": content_block.id,
                            "content": tool_result
                        })
                    except Exception as e:
                        # Tool execution failed - terminate with fallback
                        return f"Sorry, I encountered an error while searching. Please try again."
            
            # Add tool results to message chain
            if tool_results:
                messages.append({"role": "user", "content": tool_results})
            
            # Check if we've reached max rounds
            if round_num == max_rounds:
                # Final call without tools
                final_params = {
                    **self.base_params,
                    "messages": messages,
                    "system": base_params["system"]
                }
                final_response = self.client.messages.create(**final_params)
                return self._extract_text_response(final_response)
            
            # Make next API call with tools still available
            next_params = {
                **self.base_params,
                "messages": messages,
                "system": base_params["system"],
                "tools": base_params.get("tools"),
                "tool_choice": base_params.get("tool_choice")
            }
            
            try:
                next_response = self.client.messages.create(**next_params)
            except Exception as e:
                # API call failed - return fallback
                return "Sorry, I couldn't process your request. Please try again."
            
            # Check if AI wants to use more tools
            if next_response.stop_reason != "tool_use":
                # No more tool calls needed - return this response
                return self._extract_text_response(next_response)
            
            # Continue to next round
            current_response = next_response
        
        # Fallback if we somehow exit the loop
        return "Sorry, I couldn't complete your request. Please try again."
    
    def _extract_text_response(self, response):
        """
        Safely extract text from API response.
        
        Args:
            response: Anthropic API response
            
        Returns:
            Extracted text or fallback message
        """
        if not response.content:
            return "Sorry, I couldn't process your request. Please try again."
        
        # Find the first text content block
        for content_block in response.content:
            if hasattr(content_block, 'type') and content_block.type == 'text':
                if hasattr(content_block, 'text'):
                    return content_block.text
        
        # Fallback if no text content found
        return "Sorry, I received an unexpected response format. Please try again."
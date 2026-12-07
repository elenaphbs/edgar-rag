import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_generator import MAX_TOOL_ROUNDS, AIGenerator, LocalAIGenerator


class TestAIGenerator:
    """Test cases for AIGenerator"""

    def test_init(self):
        """Test AIGenerator initialization"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

        mock_anthropic.assert_called_once_with(api_key="test-api-key")

        assert generator.model == "claude-sonnet-5-5"
        assert generator.base_params["model"] == "claude-sonnet-5-5"
        assert "temperature" not in generator.base_params
        assert generator.base_params["max_tokens"] == 1500

    def test_generate_response_without_tools(self, mock_anthropic_client):
        """Test basic response generation without tools"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_anthropic.return_value = mock_anthropic_client

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Generate response
            response = generator.generate_response("What is free cash flow?")

            # Assert
            assert response == "This is a test response from Claude."

            # Verify API was called correctly
            mock_anthropic_client.messages.create.assert_called_once()
            call_args = mock_anthropic_client.messages.create.call_args[1]

            assert call_args["model"] == "claude-sonnet-5-5"
            assert "temperature" not in call_args
            assert call_args["max_tokens"] == 1500
            assert call_args["messages"] == [{"role": "user", "content": "What is free cash flow?"}]
            assert "tools" not in call_args

    def test_generate_response_with_conversation_history(self, mock_anthropic_client):
        """Test response generation with conversation history"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_anthropic.return_value = mock_anthropic_client

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            history = "Previous conversation context"
            response = generator.generate_response(
                "Follow up question", conversation_history=history
            )

            # Assert
            assert response == "This is a test response from Claude."

            # Verify system prompt includes history
            call_args = mock_anthropic_client.messages.create.call_args[1]
            assert "Previous conversation context" in call_args["system"]

    def test_generate_response_with_tools_no_tool_use(
        self, mock_anthropic_client, mock_tool_manager
    ):
        """Test response generation with tools available but not used"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_anthropic.return_value = mock_anthropic_client

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            tools = mock_tool_manager.get_tool_definitions()
            response = generator.generate_response(
                "What is EBITDA?", tools=tools, tool_manager=mock_tool_manager
            )

            # Assert
            assert response == "This is a test response from Claude."

            # Verify tools were passed to API
            call_args = mock_anthropic_client.messages.create.call_args[1]
            assert "tools" in call_args
            # Claude Sonnet 5.5 rejects "any" ('not supported for this model'); it follows the prompt's search rule
            assert call_args["tool_choice"] == {"type": "auto"}
            assert call_args["tools"] == tools

    def test_generate_response_with_tool_use(self, mock_tool_manager):
        """Test response generation when Claude requests tool use"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Mock initial response with tool use
            initial_response = Mock()
            initial_response.stop_reason = "tool_use"
            initial_response.content = [Mock()]
            initial_response.content[0].type = "tool_use"
            initial_response.content[0].name = "search_filings"
            initial_response.content[0].id = "tool_123"
            initial_response.content[0].input = {"query": "test query"}

            # Mock final response after tool execution
            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = (
                "Based on the search results, here is the answer."
            )

            # Setup client to return initial then final response
            mock_client.messages.create.side_effect = [initial_response, final_response]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            tools = mock_tool_manager.get_tool_definitions()
            response = generator.generate_response(
                "What does Alphabet's 10-K say about Google Cloud?", tools=tools, tool_manager=mock_tool_manager
            )

            # Assert
            assert response == "Based on the search results, here is the answer."

            # Verify tool was executed
            mock_tool_manager.execute_tool.assert_called_once_with(
                "search_filings", query="test query"
            )

            # Verify two API calls were made (initial + final)
            assert mock_client.messages.create.call_count == 2

    def test_generate_response_tool_use_multiple_tools(self, mock_tool_manager):
        """Test response generation when Claude requests multiple tools"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Mock initial response with multiple tool uses
            initial_response = Mock()
            initial_response.stop_reason = "tool_use"

            # Create two tool use content blocks
            tool1 = Mock()
            tool1.type = "tool_use"
            tool1.name = "search_filings"
            tool1.id = "tool_123"
            tool1.input = {"query": "first query"}

            tool2 = Mock()
            tool2.type = "tool_use"
            tool2.name = "get_filing_outline"
            tool2.id = "tool_456"
            tool2.input = {"company_name": "Alphabet"}

            initial_response.content = [tool1, tool2]

            # Mock final response
            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = "Here's the comprehensive answer."

            mock_client.messages.create.side_effect = [initial_response, final_response]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "Tell me about Alphabet's 10-K",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Assert
            assert response == "Here's the comprehensive answer."

            # Verify both tools were executed
            assert mock_tool_manager.execute_tool.call_count == 2
            mock_tool_manager.execute_tool.assert_any_call(
                "search_filings", query="first query"
            )
            mock_tool_manager.execute_tool.assert_any_call(
                "get_filing_outline", company_name="Alphabet"
            )

    def test_handle_tool_execution_conversation_flow(self, mock_tool_manager):
        """Test that tool execution properly maintains conversation flow"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Mock initial response with tool use
            initial_response = Mock()
            initial_response.stop_reason = "tool_use"
            initial_response.content = [Mock()]
            initial_response.content[0].type = "tool_use"
            initial_response.content[0].name = "search_filings"
            initial_response.content[0].id = "tool_123"
            initial_response.content[0].input = {"query": "Google Cloud revenue"}

            # Mock final response
            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = "Final answer with tool results."

            mock_client.messages.create.side_effect = [initial_response, final_response]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "What drove Google Cloud revenue?",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Verify the conversation flow in the final API call
            final_call_args = mock_client.messages.create.call_args_list[1][1]
            messages = final_call_args["messages"]

            # Should have: user message, assistant tool use, user tool results
            assert len(messages) == 3
            assert messages[0]["role"] == "user"
            assert messages[0]["content"] == "What drove Google Cloud revenue?"
            assert messages[1]["role"] == "assistant"
            assert messages[1]["content"] == initial_response.content
            assert messages[2]["role"] == "user"
            assert messages[2]["content"][0]["type"] == "tool_result"
            assert messages[2]["content"][0]["tool_use_id"] == "tool_123"
            assert messages[2]["content"][0]["content"] == "Mock search result"

    def test_generate_response_tool_execution_error(self, mock_tool_manager):
        """Test handling when tool execution fails"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Mock initial response with tool use
            initial_response = Mock()
            initial_response.stop_reason = "tool_use"
            initial_response.content = [Mock()]
            initial_response.content[0].type = "tool_use"
            initial_response.content[0].name = "search_filings"
            initial_response.content[0].id = "tool_123"
            initial_response.content[0].input = {"query": "test"}

            # Mock final response
            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = "I encountered an error searching."

            mock_client.messages.create.side_effect = [initial_response, final_response]

            # Make tool execution return error
            mock_tool_manager.execute_tool.return_value = "Error: Tool execution failed"

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "Search for something",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Should still get a response even with tool error
            assert response == "I encountered an error searching."

            # Verify error was passed to Claude in tool result
            final_call_args = mock_client.messages.create.call_args_list[1][1]
            tool_result = final_call_args["messages"][2]["content"][0]
            assert tool_result["content"] == "Error: Tool execution failed"

    def test_system_prompt_content(self):
        """Test that system prompt contains expected guidance"""
        # Test that the static system prompt has the expected content
        assert "SEC filings" in AIGenerator.SYSTEM_PROMPT
        assert "Filing Search Tool" in AIGenerator.SYSTEM_PROMPT
        assert "Filing Outline Tool" in AIGenerator.SYSTEM_PROMPT
        assert "search_filings" in AIGenerator.SYSTEM_PROMPT
        assert "get_filing_outline" in AIGenerator.SYSTEM_PROMPT
        assert "never answer from memory" in AIGenerator.SYSTEM_PROMPT
        assert "You can make up to 3 rounds of tool calls" in AIGenerator.SYSTEM_PROMPT
        assert "Brief, Concise and focused" in AIGenerator.SYSTEM_PROMPT

    def test_api_parameters_consistency(self, mock_anthropic_client):
        """Test that API parameters are consistent across calls"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_anthropic.return_value = mock_anthropic_client

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Make multiple calls
            generator.generate_response("First question")
            generator.generate_response(
                "Second question", conversation_history="Previous context"
            )

            # Verify consistent parameters across calls
            calls = mock_anthropic_client.messages.create.call_args_list

            for call in calls:
                args = call[1]
                assert args["model"] == "claude-sonnet-5-5"
                assert "temperature" not in args
                assert args["max_tokens"] == 1500

    def test_no_tool_manager_with_tool_use(self):
        """Test behavior when tools are requested but no tool_manager provided"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Mock response with tool use
            tool_response = Mock()
            tool_response.stop_reason = "tool_use"
            tool_response.content = [Mock()]
            tool_response.content[0].text = "I need to use a tool"

            mock_client.messages.create.return_value = tool_response

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute with tools but no tool_manager
            response = generator.generate_response(
                "Search for something", tools=[{"name": "test_tool"}]
            )

            # Should return the text from the tool use response
            assert response == "I need to use a tool"

            # Should only make one API call (no tool execution)
            assert mock_client.messages.create.call_count == 1

    def test_empty_tool_results(self, mock_tool_manager):
        """Test handling when no tool calls are made in tool_use response"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Mock response with tool_use stop_reason but no actual tool calls
            initial_response = Mock()
            initial_response.stop_reason = "tool_use"
            initial_response.content = []  # No tool use blocks

            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = "No tools were actually used."

            mock_client.messages.create.side_effect = [initial_response, final_response]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "Test query",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Should still get final response
            assert response == "No tools were actually used."

            # No tools should have been executed
            mock_tool_manager.execute_tool.assert_not_called()

            # Should make two API calls (initial + final)
            assert mock_client.messages.create.call_count == 2

    def test_sequential_tool_calling_max_rounds(self, mock_tool_manager):
        """Test sequential tool calling over MAX_TOOL_ROUNDS (3) rounds"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Round 1: AI makes first tool call
            round1_response = Mock()
            round1_response.stop_reason = "tool_use"
            round1_response.content = [Mock()]
            round1_response.content[0].type = "tool_use"
            round1_response.content[0].name = "get_filing_outline"
            round1_response.content[0].id = "tool_1"
            round1_response.content[0].input = {"company_name": "Alphabet"}

            # Round 2: AI makes second tool call based on first results
            round2_response = Mock()
            round2_response.stop_reason = "tool_use"
            round2_response.content = [Mock()]
            round2_response.content[0].type = "tool_use"
            round2_response.content[0].name = "search_filings"
            round2_response.content[0].id = "tool_2"
            round2_response.content[0].input = {"query": "Item 7 Google Cloud revenue"}

            # Final response after the last round
            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = (
                "Based on the filing outline and Item 7 content, here's the answer."
            )

            # Round 3: one more search
            round3_response = Mock()
            round3_response.stop_reason = "tool_use"
            round3_response.content = [Mock()]
            round3_response.content[0].type = "tool_use"
            round3_response.content[0].name = "search_filings"
            round3_response.content[0].id = "tool_3"
            round3_response.content[0].input = {"query": "Google Cloud operating income"}

            mock_client.messages.create.side_effect = [
                round1_response,
                round2_response,
                round3_response,
                final_response,
            ]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "Find Item 7 content from Alphabet's 10-K",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Assert
            assert (
                response
                == "Based on the filing outline and Item 7 content, here's the answer."
            )

            # Verify the tools were executed in sequence
            assert mock_tool_manager.execute_tool.call_count == MAX_TOOL_ROUNDS
            mock_tool_manager.execute_tool.assert_any_call(
                "get_filing_outline", company_name="Alphabet"
            )
            mock_tool_manager.execute_tool.assert_any_call(
                "search_filings", query="Item 7 Google Cloud revenue"
            )

            # One API call per round, plus the final answer
            assert mock_client.messages.create.call_count == MAX_TOOL_ROUNDS + 1

            # The final call keeps the same tools (thinking blocks are bound to
            # them) but forbids further tool use
            final_args = mock_client.messages.create.call_args_list[MAX_TOOL_ROUNDS][1]
            assert final_args["tools"] == mock_tool_manager.get_tool_definitions()
            assert final_args["tool_choice"] == {"type": "none"}

    def test_response_text_skips_thinking_block(self, mock_tool_manager):
        """The answer is taken from the text block, not a leading thinking block"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            thinking_block = Mock(type="thinking", thinking="Let me think...")
            text_block = Mock(type="text", text="Google Cloud revenues were $58,705 million.")
            response = Mock(stop_reason="end_turn", content=[thinking_block, text_block])
            mock_client.messages.create.return_value = response

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")
            result = generator.generate_response("What were Google Cloud revenues?")

            assert result == "Google Cloud revenues were $58,705 million."

    def test_sequential_tool_calling_early_termination(self, mock_tool_manager):
        """Test that sequential tool calling terminates early when AI doesn't use tools"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Round 1: AI makes tool call
            round1_response = Mock()
            round1_response.stop_reason = "tool_use"
            round1_response.content = [Mock()]
            round1_response.content[0].type = "tool_use"
            round1_response.content[0].name = "search_filings"
            round1_response.content[0].id = "tool_1"
            round1_response.content[0].input = {"query": "test query"}

            # Round 2: AI provides direct answer without tool use
            round2_response = Mock()
            round2_response.stop_reason = "stop"
            round2_response.content = [Mock()]
            round2_response.content[0].text = (
                "Here's the direct answer based on the search results."
            )

            mock_client.messages.create.side_effect = [round1_response, round2_response]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "What risks does Alphabet disclose?",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Assert
            assert response == "Here's the direct answer based on the search results."

            # Verify only one tool was executed
            assert mock_tool_manager.execute_tool.call_count == 1
            mock_tool_manager.execute_tool.assert_called_with(
                "search_filings", query="test query"
            )

            # Verify only 2 API calls were made (round1 + round2 with direct response)
            assert mock_client.messages.create.call_count == 2

    def test_sequential_tool_calling_tool_failure_stops_rounds(self, mock_tool_manager):
        """Test that tool execution failure stops sequential rounds"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client

            # Round 1: AI makes tool call that fails
            round1_response = Mock()
            round1_response.stop_reason = "tool_use"
            round1_response.content = [Mock()]
            round1_response.content[0].type = "tool_use"
            round1_response.content[0].name = "search_filings"
            round1_response.content[0].id = "tool_1"
            round1_response.content[0].input = {"query": "test query"}

            # Final response after tool failure
            final_response = Mock()
            final_response.content = [Mock()]
            final_response.content[0].text = "I encountered an error while searching."

            # Make tool execution fail
            mock_tool_manager.execute_tool.side_effect = Exception("Tool failed")

            mock_client.messages.create.side_effect = [round1_response, final_response]

            generator = AIGenerator("test-api-key", "claude-sonnet-5-5")

            # Execute
            response = generator.generate_response(
                "Search for something",
                tools=mock_tool_manager.get_tool_definitions(),
                tool_manager=mock_tool_manager,
            )

            # Assert
            assert response == "I encountered an error while searching."

            # Verify tool was attempted once
            assert mock_tool_manager.execute_tool.call_count == 1

            # Verify 2 API calls were made (round1 + final after failure)
            assert mock_client.messages.create.call_count == 2

            # Verify error was passed to Claude in tool result
            final_call_args = mock_client.messages.create.call_args_list[1][1]
            # (the last message is the instruction to answer now)
            tool_result_message = final_call_args["messages"][-2]
            assert tool_result_message["role"] == "user"
            assert (
                "Error: Tool execution failed"
                in tool_result_message["content"][0]["content"]
            )

    def _all_rounds_client(self, mock_anthropic, final_content):
        """Mock client: MAX_TOOL_ROUNDS rounds of tool use, then a final response with final_content"""
        mock_client = Mock()
        mock_anthropic.return_value = mock_client
        rounds = []
        for i in range(MAX_TOOL_ROUNDS):
            block = SimpleNamespace(
                type="tool_use", name="search_filings", id=f"tool_{i}", input={"query": "q"}
            )
            rounds.append(SimpleNamespace(stop_reason="tool_use", content=[block]))
        final = SimpleNamespace(stop_reason="end_turn", content=final_content)
        mock_client.messages.create.side_effect = rounds + [final]
        return mock_client

    def test_final_call_tells_model_to_answer_now(self, mock_tool_manager):
        """After the last tool round, a system message asks for the answer from the results so far
        (without it the model may end its turn with only a thinking block)"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            text = SimpleNamespace(type="text", text="Answer.")
            mock_client = self._all_rounds_client(mock_anthropic, [text])

            AIGenerator("k", "claude-sonnet-5-5").generate_response(
                "q", tools=mock_tool_manager.get_tool_definitions(), tool_manager=mock_tool_manager
            )

            final_messages = mock_client.messages.create.call_args_list[MAX_TOOL_ROUNDS][1]["messages"]
            assert final_messages[-2]["role"] == "user"  # tool results
            assert final_messages[-1]["role"] == "system"
            assert "answer" in final_messages[-1]["content"].lower()

    def test_final_response_without_text_does_not_crash(self, mock_tool_manager):
        """A final response with only a thinking block returns a message instead of raising"""
        with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
            thinking = SimpleNamespace(type="thinking", thinking="")
            self._all_rounds_client(mock_anthropic, [thinking])

            response = AIGenerator("k", "claude-sonnet-5-5").generate_response(
                "q", tools=mock_tool_manager.get_tool_definitions(), tool_manager=mock_tool_manager
            )

            assert isinstance(response, str) and response


def _local_message(content="", tool_calls=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))]
    )


def _local_tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments)
    )


ANTHROPIC_TOOL = {
    "name": "search_filings",
    "description": "Search filings",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}


class TestLocalAIGenerator:
    """LocalAIGenerator: same interface as AIGenerator, over an OpenAI-compatible server (Ollama / vLLM)"""

    def _generator(self, mock_openai, responses):
        client = mock_openai.return_value
        client.chat.completions.create.side_effect = responses
        return LocalAIGenerator("http://localhost:11434/v1", "qwen3:8b"), client

    @patch("ai_generator.openai.OpenAI")
    def test_converts_tools_to_openai_format(self, mock_openai):
        generator, client = self._generator(mock_openai, [_local_message("Hi")])

        assert generator.generate_response("q", tools=[ANTHROPIC_TOOL], tool_manager=Mock()) == "Hi"

        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "qwen3:8b"
        assert kwargs["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "search_filings",
                    "description": "Search filings",
                    "parameters": ANTHROPIC_TOOL["input_schema"],
                },
            }
        ]
        assert kwargs["messages"][0] == {"role": "system", "content": AIGenerator.SYSTEM_PROMPT}

    @patch("ai_generator.openai.OpenAI")
    def test_executes_tool_calls_and_returns_answer(self, mock_openai):
        call = _local_tool_call("c1", "search_filings", '{"query": "revenue", "company_name": "Apple"}')
        generator, client = self._generator(
            mock_openai, [_local_message(tool_calls=[call]), _local_message("Apple: $478,834 million")]
        )
        tool_manager = Mock()
        tool_manager.execute_tool.return_value = "[Apple 10-K] Total net sales 478,834"

        answer = generator.generate_response("q", tools=[ANTHROPIC_TOOL], tool_manager=tool_manager)

        assert answer == "Apple: $478,834 million"
        tool_manager.execute_tool.assert_called_once_with(
            "search_filings", query="revenue", company_name="Apple"
        )
        messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        assert messages[-2]["role"] == "assistant"
        assert messages[-2]["tool_calls"][0]["id"] == "c1"
        assert messages[-1] == {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "[Apple 10-K] Total net sales 478,834",
        }

    @patch("ai_generator.openai.OpenAI")
    def test_all_rounds_then_final_answer_without_tools(self, mock_openai):
        rounds = [
            _local_message(tool_calls=[_local_tool_call(f"c{i}", "search_filings", '{"query": "q"}')])
            for i in range(MAX_TOOL_ROUNDS)
        ]
        generator, client = self._generator(mock_openai, rounds + [_local_message("Final.")])
        tool_manager = Mock()
        tool_manager.execute_tool.return_value = "results"

        answer = generator.generate_response("q", tools=[ANTHROPIC_TOOL], tool_manager=tool_manager)

        assert answer == "Final."
        assert client.chat.completions.create.call_count == MAX_TOOL_ROUNDS + 1
        final = client.chat.completions.create.call_args_list[MAX_TOOL_ROUNDS].kwargs
        assert final["tool_choice"] == "none"
        assert "answer" in final["messages"][-1]["content"].lower()

    @patch("ai_generator.openai.OpenAI")
    def test_first_round_must_call_a_tool(self, mock_openai):
        """Qwen answered 'Who is the CEO of Apple?' from memory (out of date) without searching"""
        rounds = [
            _local_message(tool_calls=[_local_tool_call(f"c{i}", "search_filings", '{"query": "q"}')])
            for i in range(MAX_TOOL_ROUNDS)
        ]
        generator, client = self._generator(mock_openai, rounds + [_local_message("Final.")])
        tool_manager = Mock()
        tool_manager.execute_tool.return_value = "results"

        generator.generate_response("q", tools=[ANTHROPIC_TOOL], tool_manager=tool_manager)

        choices = [c.kwargs["tool_choice"] for c in client.chat.completions.create.call_args_list]
        assert choices == ["required", "auto", "auto", "none"]

    def test_prompt_has_no_answer_from_memory_exception(self):
        assert "without searching" not in AIGenerator.SYSTEM_PROMPT
        assert "existing knowledge" not in AIGenerator.SYSTEM_PROMPT

    @patch("ai_generator.openai.OpenAI")
    def test_conversation_history_in_system_prompt(self, mock_openai):
        generator, client = self._generator(mock_openai, [_local_message("ok")])

        generator.generate_response("q", conversation_history="User: hi\nAssistant: hello")

        system = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        assert "Previous conversation:\nUser: hi\nAssistant: hello" in system

    @patch("ai_generator.openai.OpenAI")
    def test_empty_answer_and_think_tags(self, mock_openai):
        generator, _ = self._generator(
            mock_openai, [_local_message("<think>hmm</think>\n\nAnswer."), _local_message("")]
        )
        assert generator.generate_response("q") == "Answer."
        assert generator.generate_response("q") == AIGenerator.NO_ANSWER_MESSAGE

    @patch("ai_generator.openai.OpenAI")
    def test_bad_tool_arguments_reported_to_model(self, mock_openai):
        call = _local_tool_call("c1", "search_filings", "not json")
        generator, client = self._generator(
            mock_openai, [_local_message(tool_calls=[call]), _local_message("Sorry.")]
        )

        assert generator.generate_response("q", tools=[ANTHROPIC_TOOL], tool_manager=Mock()) == "Sorry."
        messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        assert messages[-2]["role"] == "tool" and "Error" in messages[-2]["content"]

    @patch("ai_generator.openai.OpenAI")
    def test_every_tool_call_gets_a_result_when_one_fails(self, mock_openai):
        calls = [
            _local_tool_call("c1", "search_filings", "not json"),
            _local_tool_call("c2", "search_filings", '{"query": "q"}'),
        ]
        generator, client = self._generator(
            mock_openai, [_local_message(tool_calls=calls), _local_message("Done.")]
        )
        tool_manager = Mock()
        tool_manager.execute_tool.return_value = "results"

        generator.generate_response("q", tools=[ANTHROPIC_TOOL], tool_manager=tool_manager)

        messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["c1", "c2"]

    @patch("ai_generator.openai.OpenAI")
    def test_reasoning_effort_passed_only_when_set(self, mock_openai):
        client = mock_openai.return_value
        client.chat.completions.create.return_value = _local_message("ok")

        LocalAIGenerator("u", "qwen3:8b", reasoning_effort="none").generate_response("q")
        assert client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "none"

        LocalAIGenerator("u", "qwen3:8b").generate_response("q")
        assert "reasoning_effort" not in client.chat.completions.create.call_args.kwargs


class TestSystemPromptFinancialMetric:
    def test_prompt_routes_standard_figures_to_the_metric_tool(self):
        from ai_generator import AIGenerator
        assert "get_financial_metric" in AIGenerator.SYSTEM_PROMPT

    def test_prompt_example_is_not_a_real_figure(self):
        """Qwen copied the format example '$58,692 million' as Eli Lilly's revenue"""
        from ai_generator import AIGenerator
        assert "58,692" not in AIGenerator.SYSTEM_PROMPT

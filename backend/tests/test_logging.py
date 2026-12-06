"""Debug logging of the query path: tool calls, search results, question and answer"""

import logging
import os
import sys
from unittest.mock import patch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_system import RAGSystem
from search_tools import Tool, ToolManager
from tests.conftest import make_weaviate_response
from tests.test_vector_store import content_props, make_vector_store


class EchoTool(Tool):
    def get_tool_definition(self):
        return {"name": "echo", "description": "echo", "input_schema": {"type": "object"}}

    def execute(self, **kwargs):
        return f"echo {kwargs}"


def test_tool_manager_logs_and_records_tool_calls(caplog):
    manager = ToolManager()
    manager.register_tool(EchoTool())

    with caplog.at_level(logging.DEBUG, logger="search_tools"):
        manager.execute_tool("echo", query="Nvidia revenue", company_name="NVDA")

    assert "echo" in caplog.text
    assert "Nvidia revenue" in caplog.text
    assert manager.last_tool_calls == [
        {"tool": "echo", "args": {"query": "Nvidia revenue", "company_name": "NVDA"}}
    ]


def test_query_keeps_only_this_querys_tool_calls(test_config, caplog):
    with (
        patch("rag_system.DocumentProcessor"),
        patch("rag_system.VectorStore"),
        patch("rag_system.AIGenerator") as mock_ai_gen,
        patch("rag_system.SessionManager"),
    ):
        rag = RAGSystem(test_config)
        rag.tool_manager.last_tool_calls = [{"tool": "old", "args": {}}]

        def answer(**kwargs):
            kwargs["tool_manager"].last_tool_calls.append({"tool": "new", "args": {}})
            return "Nvidia's revenue was $215,938 million."

        mock_ai_gen.return_value.generate_response.side_effect = answer

        with caplog.at_level(logging.DEBUG, logger="rag_system"):
            rag.query("What was Nvidia's revenue?")

    assert rag.tool_manager.last_tool_calls == [{"tool": "new", "args": {}}]
    assert "What was Nvidia's revenue?" in caplog.text
    assert "$215,938 million" in caplog.text


def test_search_logs_query_filters_and_ranked_results(test_config, mock_weaviate, caplog):
    mock_weaviate.content.query.hybrid.return_value = make_weaviate_response(
        [content_props("Revenue was $215,938 million", item_number="8")], scores=[0.87]
    )
    store = make_vector_store(test_config)

    with caplog.at_level(logging.DEBUG, logger="vector_store"):
        store.search("total revenue", form_type="10-K")

    assert "total revenue" in caplog.text
    assert "10-K" in caplog.text
    assert "alpha=0.5" in caplog.text
    assert "0.870" in caplog.text  # score of the ranked result
    assert "Item 8" in caplog.text


def test_setup_logging_enables_debug_for_our_modules_only():
    from config import setup_logging

    setup_logging("DEBUG")

    for name in ("rag_system", "search_tools", "vector_store", "ai_generator"):
        assert logging.getLogger(name).getEffectiveLevel() == logging.DEBUG
    assert logging.getLogger("httpx").getEffectiveLevel() > logging.DEBUG

    setup_logging("INFO")
    assert logging.getLogger("search_tools").getEffectiveLevel() == logging.INFO


def test_generator_logs_each_llm_round(mock_tool_manager, caplog):
    from unittest.mock import Mock

    from ai_generator import AIGenerator

    with patch("ai_generator.anthropic.Anthropic") as mock_anthropic:
        client = Mock()
        mock_anthropic.return_value = client
        tool_round = Mock(stop_reason="tool_use")
        block = Mock(type="tool_use", id="t1", input={"query": "Nvidia revenue"})
        block.name = "search_filings"
        tool_round.content = [block]
        answer = Mock(stop_reason="end_turn")
        answer.content = [Mock(type="text", text="Not found.")]
        client.messages.create.side_effect = [tool_round, answer]

        with caplog.at_level(logging.DEBUG, logger="ai_generator"):
            AIGenerator("key", "claude-sonnet-5-5").generate_response(
                "q", tools=mock_tool_manager.get_tool_definitions(), tool_manager=mock_tool_manager
            )

    assert "round 1" in caplog.text and "tool_use" in caplog.text
    assert "round 2" in caplog.text and "end_turn" in caplog.text

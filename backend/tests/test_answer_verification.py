"""RAGSystem.query with answer verification: unsupported answers are replaced, only the
sources the answer uses are kept, and their links highlight the verifier's quote"""

from dataclasses import replace
from unittest.mock import patch

import pytest

from rag_system import UNSUPPORTED_ANSWER, RAGSystem

URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"
SEGMENTS = {"label": "Apple Inc. 10-K (2026-09-26), Item 8", "link": URL + "#:~:text=The%20Company%20manages",
            "text": "The Company manages its business primarily on a geographic basis.", "url": URL}
SIGNATURES = {"label": "Apple Inc. 10-K (2026-09-26), Item 16 (table)", "link": URL,
              "text": "| Name /s/ John Ternus | Title Chief Executive Officer |", "url": URL}
XBRL = {"label": "Apple Inc. 10-K (2026-09-26) (table)", "link": URL + "#:~:text=478%2C834",
        "text": "Apple Inc. revenue, fiscal year ended 2026-09-26: $478,834 million", "url": None}


@pytest.fixture
def rag(test_config):
    with patch("rag_system.DocumentProcessor"), patch("rag_system.VectorStore"), \
            patch("rag_system.AIGenerator"), patch("rag_system.SessionManager"):
        system = RAGSystem(replace(test_config, VERIFY_ANSWERS=True))
    system.ai_generator.generate_response.return_value = "The CEO of Apple is John Ternus."
    system.session_manager.get_conversation_history.return_value = None
    system.tool_manager.get_last_citations = lambda: [SEGMENTS, SIGNATURES]
    return system


def test_keeps_only_the_used_source_and_highlights_the_quote(rag):
    rag.ai_generator.verify.return_value = {"supported": True, "sources": [2], "quotes": {2: "John Ternus"}}

    answer, sources, links = rag.query("Who is the CEO of Apple?")

    assert answer == "The CEO of Apple is John Ternus."
    assert sources == [SIGNATURES["label"]]
    assert links == [URL + "#:~:text=John%20Ternus"]
    assert rag.last_verification == {"supported": True, "sources": [2], "quotes": {2: "John Ternus"}}
    question, checked_answer, passages = rag.ai_generator.verify.call_args.args
    assert question == "Who is the CEO of Apple?"
    assert passages == [SEGMENTS["text"], SIGNATURES["text"]]


def test_unsupported_answer_is_replaced(rag):
    """'Who was the CEO of Apple last year?' answered from a 2026 signature"""
    rag.ai_generator.verify.return_value = {"supported": False, "sources": [], "quotes": {}}

    answer, sources, links = rag.query("Who was the CEO of Apple last year?")

    assert answer == UNSUPPORTED_ANSWER
    assert sources == [] and links == []
    rag.session_manager.add_exchange.assert_not_called()  # no session id


def test_quote_not_in_the_passage_keeps_the_original_link(rag):
    rag.ai_generator.verify.return_value = {"supported": True, "sources": [1], "quotes": {1: "invented words"}}
    _, _, links = rag.query("q")
    assert links == [SEGMENTS["link"]]


def test_xbrl_source_keeps_its_figure_highlight(rag):
    rag.tool_manager.get_last_citations = lambda: [XBRL]
    rag.ai_generator.verify.return_value = {"supported": True, "sources": [1], "quotes": {1: "$478,834 million"}}
    _, sources, links = rag.query("Apple revenue?")
    assert sources == [XBRL["label"]] and links == [XBRL["link"]]


def test_answer_without_sources_is_not_verified(rag):
    rag.tool_manager.get_last_citations = lambda: []
    rag.ai_generator.generate_response.return_value = "Tencent is not in the available filings."
    answer, sources, links = rag.query("Who is the CEO of Tencent?")
    assert answer == "Tencent is not in the available filings." and sources == [] and links == []
    rag.ai_generator.verify.assert_not_called()
    assert rag.last_verification is None


def test_failed_verification_keeps_answer_and_all_sources(rag):
    rag.ai_generator.verify.return_value = None
    answer, sources, links = rag.query("q")
    assert answer == "The CEO of Apple is John Ternus."
    assert sources == [SEGMENTS["label"], SIGNATURES["label"]]
    assert links == [SEGMENTS["link"], SIGNATURES["link"]]


def test_session_history_gets_the_final_answer(rag):
    rag.ai_generator.verify.return_value = {"supported": False, "sources": [], "quotes": {}}
    rag.query("Who was the CEO of Apple last year?", session_id="s1")
    rag.session_manager.add_exchange.assert_called_once_with(
        "s1", "Who was the CEO of Apple last year?", UNSUPPORTED_ANSWER)

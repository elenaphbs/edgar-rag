"""RAGSystem.query with the evidence check: the retrieved passages are checked against the
question before the answer is written; the answer is written from the passages that pass,
which are the only sources listed, linked to the checker's quote"""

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
    system.ai_generator.generate_response.return_value = "draft written during retrieval"
    system.ai_generator.answer_from_passages.return_value = "The CEO of Apple is John Ternus."
    system.session_manager.get_conversation_history.return_value = None
    system.tool_manager.get_last_citations = lambda: [SEGMENTS, SIGNATURES]
    return system


def test_retrieval_does_not_write_the_answer(rag):
    rag.ai_generator.check_evidence.return_value = {"supported": True, "sources": [2], "quotes": {}}
    rag.query("Who is the CEO of Apple?")
    assert rag.ai_generator.generate_response.call_args.kwargs["retrieve_only"] is True


def test_answers_from_the_passages_that_pass_and_highlights_the_quote(rag):
    rag.ai_generator.check_evidence.return_value = {"supported": True, "sources": [2], "quotes": {2: "John Ternus"}}

    answer, sources, links = rag.query("Who is the CEO of Apple?")

    assert answer == "The CEO of Apple is John Ternus."
    question, passages = rag.ai_generator.check_evidence.call_args.args[:2]
    assert question == "Who is the CEO of Apple?" and passages == [SEGMENTS["text"], SIGNATURES["text"]]
    question, passages = rag.ai_generator.answer_from_passages.call_args.args[:2]
    assert question == "Who is the CEO of Apple?" and passages == [SIGNATURES["text"]]
    assert sources == [SIGNATURES["label"]]
    assert links == [URL + "#:~:text=John%20Ternus"]
    assert rag.last_evidence == {"supported": True, "sources": [2], "quotes": {2: "John Ternus"}}


def test_insufficient_evidence_refuses_without_writing_an_answer(rag):
    """'Who was the CEO of Apple last year?': the 2026 signature does not say"""
    rag.ai_generator.check_evidence.return_value = {"supported": False, "sources": [], "quotes": {}}

    answer, sources, links = rag.query("Who was the CEO of Apple last year?")

    assert answer == UNSUPPORTED_ANSWER and sources == [] and links == []
    rag.ai_generator.answer_from_passages.assert_not_called()


def test_quote_not_in_the_passage_keeps_the_original_link(rag):
    rag.ai_generator.check_evidence.return_value = {"supported": True, "sources": [1], "quotes": {1: "invented words"}}
    _, _, links = rag.query("q")
    assert links == [SEGMENTS["link"]]


def test_xbrl_source_keeps_its_figure_highlight(rag):
    rag.tool_manager.get_last_citations = lambda: [XBRL]
    rag.ai_generator.check_evidence.return_value = {"supported": True, "sources": [1], "quotes": {1: "$478,834 million"}}
    _, sources, links = rag.query("Apple revenue?")
    assert sources == [XBRL["label"]] and links == [XBRL["link"]]


def test_no_passages_keeps_the_retrieval_reply(rag):
    """No passage to check, e.g. 'which filings are available?' (outline) or a company not in the base"""
    rag.tool_manager.get_last_citations = lambda: []
    rag.ai_generator.generate_response.return_value = "Tencent is not in the available filings."
    answer, sources, links = rag.query("Who is the CEO of Tencent?")
    assert answer == "Tencent is not in the available filings." and sources == [] and links == []
    rag.ai_generator.check_evidence.assert_not_called()
    rag.ai_generator.answer_from_passages.assert_not_called()
    assert rag.last_evidence is None


def test_no_passages_and_no_reply_refuses(rag):
    rag.tool_manager.get_last_citations = lambda: []
    rag.ai_generator.generate_response.return_value = ""
    answer, _, _ = rag.query("q")
    assert answer == UNSUPPORTED_ANSWER


def test_failed_check_answers_from_all_passages(rag):
    rag.ai_generator.check_evidence.return_value = None
    answer, sources, links = rag.query("q")
    assert answer == "The CEO of Apple is John Ternus."
    assert rag.ai_generator.answer_from_passages.call_args.args[1] == [SEGMENTS["text"], SIGNATURES["text"]]
    assert sources == [SEGMENTS["label"], SIGNATURES["label"]]
    assert links == [SEGMENTS["link"], SIGNATURES["link"]]


def test_conversation_history_reaches_the_check_and_the_answer(rag):
    rag.session_manager.get_conversation_history.return_value = "User: Apple revenue?"
    rag.ai_generator.check_evidence.return_value = {"supported": True, "sources": [1], "quotes": {}}
    rag.query("And its CEO?", session_id="s1")
    assert rag.ai_generator.check_evidence.call_args.args[2] == "User: Apple revenue?"
    assert rag.ai_generator.answer_from_passages.call_args.args[2] == "User: Apple revenue?"


def test_session_history_gets_the_final_answer(rag):
    rag.ai_generator.check_evidence.return_value = {"supported": False, "sources": [], "quotes": {}}
    rag.query("Who was the CEO of Apple last year?", session_id="s1")
    rag.session_manager.add_exchange.assert_called_once_with(
        "s1", "Who was the CEO of Apple last year?", UNSUPPORTED_ANSWER)

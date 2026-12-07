"""Evidence check: do the retrieved passages answer the question, which ones, and quotes"""

from types import SimpleNamespace
from unittest.mock import patch

from ai_generator import (EVIDENCE_SYSTEM_PROMPT, AIGenerator, LocalAIGenerator, answer_prompt, evidence_prompt,
                          parse_verification)


class TestParseVerification:
    def test_valid(self):
        text = '{"supported": true, "sources": [2], "quotes": {"2": "John Ternus"}}'
        assert parse_verification(text, 5) == {"supported": True, "sources": [2], "quotes": {2: "John Ternus"}}

    def test_code_block_and_thinking_are_ignored(self):
        text = '<think>check</think>\n```json\n{"supported": false, "sources": [], "quotes": {}}\n```'
        assert parse_verification(text, 5) == {"supported": False, "sources": [], "quotes": {}}

    def test_out_of_range_and_duplicate_sources_are_dropped(self):
        text = '{"supported": true, "sources": [1, 9, 1, 0], "quotes": {"9": "x", "1": "a"}}'
        assert parse_verification(text, 3) == {"supported": True, "sources": [1], "quotes": {1: "a"}}

    def test_supported_without_sources_is_unusable(self):
        """Keeping no citation for a supported answer would hide its evidence"""
        assert parse_verification('{"supported": true, "sources": []}', 3) is None

    def test_unparseable(self):
        assert parse_verification("The answer is supported.", 3) is None
        assert parse_verification('{"sources": [1]}', 3) is None  # no verdict


class TestEvidencePrompt:
    def test_numbers_the_passages(self):
        prompt = evidence_prompt("Who is Apple's CEO?", ["first passage", "second passage"])
        assert "Question: Who is Apple's CEO?" in prompt
        assert "Answer:" not in prompt  # checked before any answer is written
        assert "[1]\nfirst passage" in prompt and "[2]\nsecond passage" in prompt

    def test_previous_conversation_resolves_follow_ups(self):
        prompt = evidence_prompt("And last quarter?", ["p"], "User: Apple revenue?\nAssistant: $478,834 million")
        assert "Previous conversation:\nUser: Apple revenue?" in prompt

    def test_rules_cover_every_company_and_the_period(self):
        """cmp-01: only Visa was retrieved; nan-06: 'last year' is not the period of the filing"""
        assert "every company" in EVIDENCE_SYSTEM_PROMPT
        assert "period" in EVIDENCE_SYSTEM_PROMPT

    def test_latest_means_each_companys_own_latest_report(self):
        """cmp-01: Visa's fiscal year ends in September, Mastercard's in December; the checker
        rejected the comparison for 'different periods' with both figures present"""
        assert "own most recent" in EVIDENCE_SYSTEM_PROMPT

    def test_reason_comes_before_the_verdict(self):
        """A one-sentence reason first made the checker reject the Visa-only case reliably"""
        assert EVIDENCE_SYSTEM_PROMPT.index('"reason"') < EVIDENCE_SYSTEM_PROMPT.index('"supported"')


class TestParseIgnoresReason:
    def test_reason_is_dropped(self):
        text = '{"reason": "both figures are there", "supported": true, "sources": [1], "quotes": {}}'
        assert parse_verification(text, 1) == {"supported": True, "sources": [1], "quotes": {}}


class TestAnswerPrompt:
    def test_numbers_the_passages(self):
        prompt = answer_prompt("Who is Apple's CEO?", ["| /s/ John Ternus | CEO |"])
        assert "Question: Who is Apple's CEO?" in prompt
        assert "[1]\n| /s/ John Ternus | CEO |" in prompt


def _anthropic_response(text):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def _openai_response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))])


VERDICT = '{"supported": true, "sources": [1], "quotes": {"1": "John Ternus"}}'


class TestCheckEvidence:
    @patch("ai_generator.anthropic.Anthropic")
    def test_anthropic(self, mock_anthropic):
        client = mock_anthropic.return_value
        client.messages.create.return_value = _anthropic_response(VERDICT)
        generator = AIGenerator("key", "claude-sonnet-5-5")

        result = generator.check_evidence("q", ["| /s/ John Ternus | CEO |"])

        assert result == {"supported": True, "sources": [1], "quotes": {1: "John Ternus"}}
        kwargs = client.messages.create.call_args.kwargs
        assert "tools" not in kwargs
        assert kwargs["system"] == EVIDENCE_SYSTEM_PROMPT
        assert "[1]\n| /s/ John Ternus | CEO |" in kwargs["messages"][0]["content"]

    @patch("ai_generator.openai.OpenAI")
    def test_local(self, mock_openai):
        client = mock_openai.return_value
        client.chat.completions.create.return_value = _openai_response(VERDICT)
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-8b")

        assert generator.check_evidence("q", ["| /s/ John Ternus | CEO |"])["sources"] == [1]
        assert "tools" not in client.chat.completions.create.call_args.kwargs

    @patch("ai_generator.openai.OpenAI")
    def test_api_error_returns_none(self, mock_openai):
        mock_openai.return_value.chat.completions.create.side_effect = Exception("down")
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-8b")
        assert generator.check_evidence("q", ["p"]) is None


class TestVerifyOutputCap:
    """The verdict is a short JSON; a model that loops must not take a minute (nan-03 took 57 s)"""

    @patch("ai_generator.openai.OpenAI")
    def test_local_caps_output(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value = _openai_response(VERDICT)
        LocalAIGenerator("http://localhost:8001/v1", "qwen3-30b-a3b").check_evidence("q", ["p"])
        assert mock_openai.return_value.chat.completions.create.call_args.kwargs["max_tokens"] <= 400

    @patch("ai_generator.anthropic.Anthropic")
    def test_anthropic_caps_output(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _anthropic_response(VERDICT)
        AIGenerator("key", "claude-sonnet-5-5").check_evidence("q", ["p"])
        assert mock_anthropic.return_value.messages.create.call_args.kwargs["max_tokens"] <= 400


class TestAnswerFromPassages:
    """The answer is written from the checked passages only, without tools"""

    @patch("ai_generator.openai.OpenAI")
    def test_local(self, mock_openai):
        client = mock_openai.return_value
        client.chat.completions.create.return_value = _openai_response("The CEO of Apple is John Ternus.")
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-30b-a3b")

        answer = generator.answer_from_passages("Who is the CEO of Apple?", ["| /s/ John Ternus | CEO |"], "User: hi")

        assert answer == "The CEO of Apple is John Ternus."
        kwargs = client.chat.completions.create.call_args.kwargs
        assert "tools" not in kwargs
        system, user = kwargs["messages"]
        assert "Previous conversation:\nUser: hi" in system["content"]
        assert "[1]\n| /s/ John Ternus | CEO |" in user["content"]

    @patch("ai_generator.anthropic.Anthropic")
    def test_anthropic(self, mock_anthropic):
        client = mock_anthropic.return_value
        client.messages.create.return_value = _anthropic_response("John Ternus.")
        generator = AIGenerator("key", "claude-sonnet-5-5")

        assert generator.answer_from_passages("q", ["p"]) == "John Ternus."
        kwargs = client.messages.create.call_args.kwargs
        assert "tools" not in kwargs and "[1]\np" in kwargs["messages"][0]["content"]


def _tool_call_response(name="search_filings", args='{"query": "CEO", "company_name": "Apple"}'):
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name=name, arguments=args))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]),
                                                    finish_reason="tool_calls")])


class TestRetrieveOnly:
    """Retrieval without the final answer call: the answer is written after the evidence check"""

    @patch("ai_generator.openai.OpenAI")
    def test_no_final_call_after_the_last_round(self, mock_openai):
        client = mock_openai.return_value
        client.chat.completions.create.side_effect = [_tool_call_response(), _tool_call_response()]
        tool_manager = SimpleNamespace(execute_tool=lambda name, **kw: "result")
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-30b-a3b")

        draft = generator.generate_response("q", tools=[{"name": "search_filings", "description": "d",
                                                         "input_schema": {}}],
                                            tool_manager=tool_manager, retrieve_only=True)

        assert draft == ""
        assert client.chat.completions.create.call_count == 2

    @patch("ai_generator.openai.OpenAI")
    def test_text_reply_is_returned_as_draft(self, mock_openai):
        """Used only when no passage was retrieved (e.g. a list of the available filings)"""
        client = mock_openai.return_value
        client.chat.completions.create.side_effect = [_tool_call_response(), _openai_response("draft")]
        tool_manager = SimpleNamespace(execute_tool=lambda name, **kw: "result")
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-30b-a3b")

        assert generator.generate_response("q", tools=[{"name": "search_filings", "description": "d",
                                                        "input_schema": {}}],
                                           tool_manager=tool_manager, retrieve_only=True) == "draft"

    @patch("ai_generator.anthropic.Anthropic")
    def test_anthropic_no_final_call(self, mock_anthropic):
        client = mock_anthropic.return_value
        tool_use = SimpleNamespace(type="tool_use", id="t1", name="search_filings", input={"query": "x"})
        client.messages.create.return_value = SimpleNamespace(content=[tool_use], stop_reason="tool_use")
        tool_manager = SimpleNamespace(execute_tool=lambda name, **kw: "result")
        generator = AIGenerator("key", "claude-sonnet-5-5")

        assert generator.generate_response("q", tools=[{"name": "search_filings"}], tool_manager=tool_manager,
                                           retrieve_only=True) == ""
        assert client.messages.create.call_count == 2

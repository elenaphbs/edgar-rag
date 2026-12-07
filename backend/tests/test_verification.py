"""Answer verification: is the answer supported by the cited passages, which ones, and quotes"""

from types import SimpleNamespace
from unittest.mock import patch

from ai_generator import AIGenerator, LocalAIGenerator, parse_verification, verification_prompt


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


class TestVerificationPrompt:
    def test_numbers_the_passages(self):
        prompt = verification_prompt("Who is Apple's CEO?", "John Ternus.", ["first passage", "second passage"])
        assert "Question: Who is Apple's CEO?" in prompt
        assert "Answer: John Ternus." in prompt
        assert "[1]\nfirst passage" in prompt and "[2]\nsecond passage" in prompt


def _anthropic_response(text):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def _openai_response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))])


VERDICT = '{"supported": true, "sources": [1], "quotes": {"1": "John Ternus"}}'


class TestVerify:
    @patch("ai_generator.anthropic.Anthropic")
    def test_anthropic(self, mock_anthropic):
        client = mock_anthropic.return_value
        client.messages.create.return_value = _anthropic_response(VERDICT)
        generator = AIGenerator("key", "claude-sonnet-5-5")

        result = generator.verify("q", "John Ternus.", ["| /s/ John Ternus | CEO |"])

        assert result == {"supported": True, "sources": [1], "quotes": {1: "John Ternus"}}
        kwargs = client.messages.create.call_args.kwargs
        assert "tools" not in kwargs
        assert "[1]\n| /s/ John Ternus | CEO |" in kwargs["messages"][0]["content"]

    @patch("ai_generator.openai.OpenAI")
    def test_local(self, mock_openai):
        client = mock_openai.return_value
        client.chat.completions.create.return_value = _openai_response(VERDICT)
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-8b")

        assert generator.verify("q", "John Ternus.", ["| /s/ John Ternus | CEO |"])["sources"] == [1]
        assert "tools" not in client.chat.completions.create.call_args.kwargs

    @patch("ai_generator.openai.OpenAI")
    def test_api_error_returns_none(self, mock_openai):
        mock_openai.return_value.chat.completions.create.side_effect = Exception("down")
        generator = LocalAIGenerator("http://localhost:8001/v1", "qwen3-8b")
        assert generator.verify("q", "a", ["p"]) is None


class TestVerifyOutputCap:
    """The verdict is a short JSON; a model that loops must not take a minute (nan-03 took 57 s)"""

    @patch("ai_generator.openai.OpenAI")
    def test_local_caps_output(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value = _openai_response(VERDICT)
        LocalAIGenerator("http://localhost:8001/v1", "qwen3-30b-a3b").verify("q", "a", ["p"])
        assert mock_openai.return_value.chat.completions.create.call_args.kwargs["max_tokens"] <= 400

    @patch("ai_generator.anthropic.Anthropic")
    def test_anthropic_caps_output(self, mock_anthropic):
        mock_anthropic.return_value.messages.create.return_value = _anthropic_response(VERDICT)
        AIGenerator("key", "claude-sonnet-5-5").verify("q", "a", ["p"])
        assert mock_anthropic.return_value.messages.create.call_args.kwargs["max_tokens"] <= 400

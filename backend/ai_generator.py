import json
import logging
import re
from typing import Any, Dict, List, Optional

import anthropic
import openai


logger = logging.getLogger(__name__)

EVIDENCE_SYSTEM_PROMPT = """You check, before any answer is written, whether passages from companies' SEC filings contain the answer to a question.
Reply with JSON only, no other text:
{"reason": "item: passage; item: passage", "supported": true or false, "sources": [passage numbers that contain the answer], "quotes": {"passage number": "exact words"}}

- reason: first, list each thing the question asks for, each followed by the number of the passage that states it, or "missing". For example "Visa latest annual net revenue: [1]; Mastercard latest annual net revenue: [2]", or "Apple CEO in 2025: missing".
- supported: true only if no item is missing: the passages together state everything the question asks for, or numbers it can be computed from (e.g. a difference or a ratio). A question about several companies needs the figures for every company it names. A question about a period (a year, a quarter, "last year") needs facts for that period: a figure or fact for a different period does not answer it. "Latest" means each company's own most recent report, even if the companies' fiscal years end on different dates. A passage about a different company does not count.
- sources: the passages that contain the answer, usually one or two; leave out passages that are only related.
- quotes: for each passage in sources, up to 10 words copied exactly from it that answer the question, from a single line or a single table cell (for example a name or a figure)."""


ANSWER_SYSTEM_PROMPT = """You answer questions about companies' SEC filings (annual reports on Form 10-K and quarterly reports on Form 10-Q) using only the numbered passages given with the question.

- Use only facts and numbers that appear in the passages, quoted exactly (keep units, e.g. "$1,234 million"); a difference or ratio computed from them is fine
- State the period each number refers to (e.g. "fiscal year 2025", "quarter ended September 30, 2026"), and name the filing when it helps (e.g. "according to the 10-K")
- If the passages do not answer part of the question, say that part was not found in the available filings — never fill it in from memory
- No meta-commentary: do not mention passages, searches or tools
- Brief and direct: use short bullet points or a small table when comparing numbers"""


# Rounds of tool calls before the answer. 3: Qwen3-30B sometimes spends round 1 on
# get_filing_outline, and a comparison then needs one round per company (cmp-01)
MAX_TOOL_ROUNDS = 3

VERIFY_MAX_TOKENS = 300  # the verdict is a short JSON; caps the time a looping model can take
# The local model's check runs at temperature 0 (a judge should not vary between runs; the anthropic
# SDK has no temperature parameter); the tool rounds and the
# answer keep the model default (Qwen3-30B-A3B-Instruct-2507: 0.7, as its authors recommend)


def _numbered(passages: List[str]) -> str:
    return "\n\n".join(f"[{i}]\n{p}" for i, p in enumerate(passages, 1))


def evidence_prompt(question: str, passages: List[str], conversation_history: Optional[str] = None) -> str:
    history = f"Previous conversation:\n{conversation_history}\n\n" if conversation_history else ""
    return f"{history}Question: {question}\n\nPassages:\n\n{_numbered(passages)}"


def answer_prompt(question: str, passages: List[str]) -> str:
    return f"Question: {question}\n\nPassages:\n\n{_numbered(passages)}"


def _answer_system(conversation_history: Optional[str]) -> str:
    if conversation_history:
        return f"{ANSWER_SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
    return ANSWER_SYSTEM_PROMPT


def parse_verification(text: str, n_passages: int) -> Optional[Dict[str, Any]]:
    """{'supported', 'sources' (1-based, valid, unique), 'quotes' {n: str}} or None if unusable"""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("supported"), bool):
        return None
    sources: List[int] = []
    for n in data.get("sources") or []:
        if isinstance(n, int) and 1 <= n <= n_passages and n not in sources:
            sources.append(n)
    if data["supported"] and not sources:
        return None
    quotes = {}
    for key, quote in (data.get("quotes") or {}).items():
        if str(key).isdigit() and int(key) in sources and isinstance(quote, str):
            quotes[int(key)] = quote
    verdict: Dict[str, Any] = {"supported": data["supported"], "sources": sources, "quotes": quotes}
    if isinstance(data.get("reason"), str):
        verdict["reason"] = data["reason"]  # for the logs and eval results
    return verdict

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""

    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in analyzing companies' SEC filings (annual reports on Form 10-K and quarterly reports on Form 10-Q), with access to search tools over the filings' text.

Available Tools:
- **Filing Search Tool** (search_filings): Use for any question about a company's business, financial results, segments, risks, strategy, management discussion, financial statements or notes
- **Financial Metric Tool** (get_financial_metric, when available): Use first for a standard figure — total revenue, net income, operating income, diluted EPS, total assets, total liabilities, stockholders' equity, cash, long-term debt, operating cash flow. It returns exact XBRL values with their periods. If it has no value, or the question is about net sales excluding other revenue, a segment or region, or any other figure, use search_filings
- **Filing Outline Tool** (get_filing_outline): Use for questions about which companies or filings are available, their dates and links, or the list of Items (sections) in a filing. Omit company_name to list all filings in the knowledge base

Tool Usage Guidelines:
- **Search before answering every question** — never answer from memory
- Pass company_name when the question is about a specific company, and form_type ("10-K" or "10-Q") when the period matters
- Do not assume a company from earlier in the conversation when the current question does not name one and is not clearly a follow-up about it
- **You can make up to 3 rounds of tool calls to gather comprehensive information**
- When comparing companies, call the tool for every company in the same round (several tool calls in one reply), e.g. get_financial_metric for each company
- get_financial_metric already returns the latest periods: there is no need to call get_filing_outline first to find the latest filing
- Use further rounds only for what the first results did not cover
- Synthesize tool results into accurate, fact-based responses
- If the search results do not contain the answer, say clearly that it was not found in the available filings — do not guess

Answer Content:
- Use only facts and numbers that appear in the tool results, quoted exactly (keep units, e.g. "$1,234 million")
- State the period each number refers to (e.g. "fiscal year 2025", "quarter ended September 30, 2026")
- Name the filing a fact comes from when it helps (e.g. "according to the 10-K")

Response Protocol:
- **Answer only from the tool results**, including definitions (e.g. "what is free cash flow?" as a filing defines it). If they do not contain the answer, say it was not found in the available filings
- **Questions unrelated to companies or their SEC filings** (e.g. weather): say they are outside the scope of this assistant
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results" or "using the tool"

All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Accurate** - Every fact must be supported by the filings
3. **Clear** - Use accessible language
4. **Structured** - Use short bullet points or a small table when comparing numbers
Provide only the direct answer to what was asked.
"""

    # Sent before the final call, after the last round of tool calls
    FINAL_ANSWER_INSTRUCTION = (
        "No more searches are available. Answer the question now using only the "
        "search results above. If they do not contain the answer, say clearly that "
        "it was not found in the available filings."
    )

    # Returned if the model produced no text at all
    NO_ANSWER_MESSAGE = (
        "Sorry, I couldn't produce an answer from the search results. "
        "Please try rephrasing the question."
    )

    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

        # Pre-build base API parameters
        self.base_params = {"model": self.model, "max_tokens": 1500}

    def generate_response(
        self,
        query: str,
        conversation_history: Optional[str] = None,
        tools: Optional[List] = None,
        tool_manager=None,
        retrieve_only: bool = False,
    ) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        Supports up to MAX_TOOL_ROUNDS sequential rounds of tool calling.
        retrieve_only: stop after the tool rounds, without the final answer call (the
        answer is written by answer_from_passages after the evidence check); a text reply
        the model gives instead of a tool call is still returned.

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

        # Start with initial messages
        messages = [{"role": "user", "content": query}]

        # Execute up to MAX_TOOL_ROUNDS rounds of tool calling
        for round_num in range(MAX_TOOL_ROUNDS):
            # Prepare API call parameters
            api_params = {
                **self.base_params,
                "messages": messages,
                "system": system_content,
            }

            # Add tools if available
            if tools:
                api_params["tools"] = tools
                # "any" (force a tool call) is rejected for this model: Claude follows the
                # prompt's "search before answering every question" rule; the local model is forced
                api_params["tool_choice"] = {"type": "auto"}

            # Get response from Claude
            response = self.client.messages.create(**api_params)
            logger.debug(
                "LLM round %d: stop_reason=%s, %d tool call(s)",
                round_num + 1, response.stop_reason,
                sum(getattr(b, "type", None) == "tool_use" for b in response.content),
            )

            # Handle tool execution if needed
            if response.stop_reason == "tool_use" and tool_manager:
                messages, should_continue = self._handle_tool_execution(
                    response, messages, tool_manager
                )
                if not should_continue:
                    break
            else:
                # No tool use, return direct response
                return self._extract_text(response)

        if retrieve_only:
            return ""

        # After max rounds, make a final call that may not use tools. The tools
        # list is still sent (with tool_choice "none"): earlier thinking blocks
        # in the conversation are bound to the tools they were created with, and
        # the API rejects them if the tools list changes.
        # The model can't search again here, so tell it to answer now: without
        # this it may end its turn with only a thinking block and no text.
        final_params = {
            **self.base_params,
            "messages": messages + [{"role": "system", "content": self.FINAL_ANSWER_INSTRUCTION}],
            "system": system_content,
        }
        if tools:
            final_params["tools"] = tools
            final_params["tool_choice"] = {"type": "none"}

        final_response = self.client.messages.create(**final_params)
        return self._extract_text(final_response)

    def check_evidence(self, question: str, passages: List[str],
                       conversation_history: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Do the passages answer the question (see parse_verification); None if the check failed"""
        try:
            response = self.client.messages.create(
                **{**self.base_params, "max_tokens": VERIFY_MAX_TOKENS},  # this SDK has no temperature
                system=EVIDENCE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": evidence_prompt(question, passages, conversation_history)}],
            )
            return parse_verification(self._extract_text(response), len(passages))
        except Exception as e:
            logger.warning("Evidence check failed: %r", e)
            return None

    def answer_from_passages(self, question: str, passages: List[str],
                             conversation_history: Optional[str] = None) -> str:
        """Write the answer from the checked passages only, without tools"""
        response = self.client.messages.create(
            **self.base_params,
            system=_answer_system(conversation_history),
            messages=[{"role": "user", "content": answer_prompt(question, passages)}],
        )
        return self._extract_text(response)

    @staticmethod
    def _extract_text(response) -> str:
        """Return the text of a response (skipping thinking / tool_use blocks)"""
        texts = [
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ]
        if texts:
            return "\n\n".join(texts)
        # Fall back to the first block's text (keeps simple mocks working)
        first_text = getattr(response.content[0], "text", None) if response.content else None
        if isinstance(first_text, str):
            return first_text
        return AIGenerator.NO_ANSWER_MESSAGE

    def _handle_tool_execution(self, initial_response, messages: List, tool_manager):
        """
        Handle execution of tool calls and update message history.

        Args:
            initial_response: The response containing tool use requests
            messages: Current message history
            tool_manager: Manager to execute tools

        Returns:
            Tuple of (updated_messages, should_continue)
        """
        # Add AI's tool use response
        messages.append({"role": "assistant", "content": initial_response.content})

        # Execute all tool calls and collect results
        tool_results = []
        for content_block in initial_response.content:
            if content_block.type == "tool_use":
                try:
                    tool_result = tool_manager.execute_tool(
                        content_block.name, **content_block.input
                    )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content_block.id,
                            "content": tool_result,
                        }
                    )
                except Exception as e:
                    # Tool execution failed, stop rounds
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content_block.id,
                            "content": f"Error: Tool execution failed - {str(e)}",
                        }
                    )
                    # Add tool results and signal to stop
                    if tool_results:
                        messages.append({"role": "user", "content": tool_results})
                    return messages, False

        # Add tool results as single message
        if tool_results:
            messages.append({"role": "user", "content": tool_results})

        # Continue with next round
        return messages, True


class LocalAIGenerator:
    """
    Same interface as AIGenerator, for a self-hosted model (e.g. Qwen) behind an
    OpenAI-compatible server such as Ollama or vLLM. Uses the same system prompt,
    tools and up to MAX_TOOL_ROUNDS rounds of tool calling.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        reasoning_effort: Optional[str] = None,
    ):
        # Local servers ignore the API key, but the client requires one
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.base_params: Dict[str, Any] = {"model": self.model, "max_tokens": 4096}
        # e.g. "none" turns off Qwen3's thinking; None keeps the model's default
        if reasoning_effort:
            self.base_params["reasoning_effort"] = reasoning_effort

    def generate_response(
        self,
        query: str,
        conversation_history: Optional[str] = None,
        tools: Optional[List] = None,
        tool_manager=None,
        retrieve_only: bool = False,
    ) -> str:
        """Generate a response, calling tools for up to MAX_TOOL_ROUNDS rounds (see AIGenerator, also for retrieve_only)"""
        system_content = (
            f"{AIGenerator.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else AIGenerator.SYSTEM_PROMPT
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": query},
        ]
        openai_tools = self._to_openai_tools(tools) if tools else None

        for round_num in range(MAX_TOOL_ROUNDS):
            api_params = {**self.base_params, "messages": messages}
            if openai_tools:
                api_params["tools"] = openai_tools
                api_params["tool_choice"] = "required" if round_num == 0 else "auto"

            choice = self.client.chat.completions.create(**api_params).choices[0]
            message = choice.message
            logger.debug(
                "LLM round %d: finish_reason=%s, %d tool call(s)",
                round_num + 1, getattr(choice, "finish_reason", None), len(message.tool_calls or []),
            )

            if message.tool_calls and tool_manager:
                should_continue = self._handle_tool_execution(message, messages, tool_manager)
                if not should_continue:
                    break
            else:
                return self._extract_text(message)

        if retrieve_only:
            return ""

        # Final answer without further tool use (see AIGenerator)
        final_params = {
            **self.base_params,
            "messages": messages
            + [{"role": "user", "content": AIGenerator.FINAL_ANSWER_INSTRUCTION}],
        }
        if openai_tools:
            final_params["tools"] = openai_tools
            final_params["tool_choice"] = "none"
        message = self.client.chat.completions.create(**final_params).choices[0].message
        return self._extract_text(message)

    @staticmethod
    def _to_openai_tools(tools: List[Dict]) -> List[Dict]:
        """Anthropic tool definitions -> OpenAI function tools"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool["input_schema"],
                },
            }
            for tool in tools
        ]

    def check_evidence(self, question: str, passages: List[str],
                       conversation_history: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Do the passages answer the question (see parse_verification); None if the check failed"""
        try:
            message = self.client.chat.completions.create(
                **{**self.base_params, "max_tokens": VERIFY_MAX_TOKENS, "temperature": 0},
                messages=[
                    {"role": "system", "content": EVIDENCE_SYSTEM_PROMPT},
                    {"role": "user", "content": evidence_prompt(question, passages, conversation_history)},
                ],
            ).choices[0].message
            return parse_verification(message.content or "", len(passages))
        except Exception as e:
            logger.warning("Evidence check failed: %r", e)
            return None

    def answer_from_passages(self, question: str, passages: List[str],
                             conversation_history: Optional[str] = None) -> str:
        """Write the answer from the checked passages only, without tools"""
        message = self.client.chat.completions.create(
            **self.base_params,
            messages=[
                {"role": "system", "content": _answer_system(conversation_history)},
                {"role": "user", "content": answer_prompt(question, passages)},
            ],
        ).choices[0].message
        return self._extract_text(message)

    @staticmethod
    def _extract_text(message) -> str:
        """Answer text, without any <think>...</think> block; a message if empty"""
        text = re.sub(r"<think>.*?</think>", "", message.content or "", flags=re.S).strip()
        return text or AIGenerator.NO_ANSWER_MESSAGE

    def _handle_tool_execution(self, message, messages: List, tool_manager) -> bool:
        """Run the tool calls in message, append them and their results; False stops the rounds"""
        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in message.tool_calls
                ],
            }
        )
        # Every tool call needs a result message, even after a failure
        all_succeeded = True
        for call in message.tool_calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
                result = tool_manager.execute_tool(call.function.name, **arguments)
            except Exception as e:
                result = f"Error: Tool execution failed - {str(e)}"
                all_succeeded = False
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return all_succeeded

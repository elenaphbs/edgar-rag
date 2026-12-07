import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Protocol

from citation import cite
from financial_facts import METRICS, FinancialFactStore, format_fact
from vector_store import SearchResults, VectorStore, is_placeholder_company, not_found_message

logger = logging.getLogger(__name__)


class Tool(ABC):
    """Abstract base class for all tools"""

    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters"""
        pass


class FilingSearchTool(Tool):
    """Tool for searching SEC filing content with company name resolution"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []  # Track sources from last search
        self.last_source_links = []  # Track passage links from last search
        self.last_source_texts = []  # Passage of each source, for answer verification
        self.last_source_urls = []  # Filing URL without fragment, to re-anchor the link on a quote

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "search_filings",
            "description": "Search the text of companies' SEC 10-K and 10-Q filings (business, risk factors, MD&A, financial statements and notes) with company and filing type filtering",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for in the filings, e.g. 'Google Cloud revenue growth'",
                    },
                    "company_name": {
                        "type": "string",
                        "description": "Company name or ticker (e.g. 'Alphabet', 'MSFT', 'Tesla'). Omit it when the question is not about a specific company, to search all filings",
                    },
                    "form_type": {
                        "type": "string",
                        "enum": ["10-K", "10-Q"],
                        "description": "10-K for the annual report, 10-Q for the latest quarterly report",
                    },
                },
                "required": ["query"],
            },
        }

    def execute(
        self,
        query: str,
        company_name: Optional[str] = None,
        form_type: Optional[str] = None,
    ) -> str:
        """
        Execute the search tool with given parameters.

        Args:
            query: What to search for
            company_name: Optional company filter
            form_type: Optional filing type filter

        Returns:
            Formatted search results or error message
        """

        # Use the vector store's unified search interface
        results = self.store.search(
            query=query, company_name=company_name, form_type=form_type
        )

        # Handle errors
        if results.error:
            return results.error

        # Handle empty results
        if results.is_empty():
            filter_info = ""
            if company_name:
                filter_info += f" for company '{company_name}'"
            if form_type:
                filter_info += f" in {form_type} filings"
            return f"No relevant content found{filter_info}."

        # Format and return results
        return self._format_results(results)

    def _format_results(self, results: SearchResults) -> str:
        """Format search results with filing and Item context"""
        formatted = []
        sources = []  # Track sources for the UI
        source_links = []  # Track passage links for the UI
        texts, urls = [], []

        for doc, meta in zip(results.documents, results.metadata):
            company = meta.get("company", "unknown")
            form = meta.get("form", "")
            period = meta.get("period_of_report", "")
            item_number = meta.get("item_number")
            section_title = meta.get("section_title")

            # Build context header
            header = f"[{company} {form} ({period})"
            if item_number:
                header += f" - Item {item_number}: {section_title}"
            header += "]"

            # Track source for the UI, with a link that highlights the passage
            citation = cite(
                {
                    "text": doc,
                    "url": meta.get("filing_link") or "",
                    "company": company,
                    "form": form,
                    "period_of_report": period,
                    "section": f"Item {item_number}" if item_number else None,
                }
            )
            if meta.get("is_table"):
                citation["label"] += " (table)"
            sources.append(citation["label"])
            source_links.append(citation["url"] if meta.get("filing_link") else None)
            texts.append(doc)
            urls.append(meta.get("filing_link") or None)

            formatted.append(f"{header}\n{doc}")

        # Store sources and links for retrieval. Accumulate across searches in
        # the same query (e.g. one search per company when comparing two), so
        # sources of the earlier search are not lost; reset_sources() clears them.
        for source, link, text, url in zip(sources, source_links, texts, urls):
            if (source, link) not in zip(self.last_sources, self.last_source_links):
                self.last_sources.append(source)
                self.last_source_links.append(link)
                self.last_source_texts.append(text)
                self.last_source_urls.append(url)

        return "\n\n".join(formatted)


class FilingOutlineTool(Tool):
    """Tool for listing a company's filings and their Items (sections)"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "get_filing_outline",
            "description": "List the filings in the knowledge base (company, form, period, filing date, link). Without company_name, lists every filing of every company; with company_name, lists that company's filings and the Items (sections) in each",
            "input_schema": {
                "type": "object",
                "properties": {
                    "company_name": {
                        "type": "string",
                        "description": "Optional company name or ticker (e.g. 'Alphabet', 'MSFT'); omit to list all filings",
                    }
                },
                "required": [],
            },
        }

    def execute(self, company_name: Optional[str] = None) -> str:
        """
        Execute the outline tool to list filings and their structure.

        Args:
            company_name: Optional company name or ticker; None lists all filings

        Returns:
            Formatted outline or error message
        """
        # No company: list every filing in the knowledge base (without Items,
        # which would make the list very long)
        if not company_name or is_placeholder_company(company_name):
            try:
                filings = self.store.get_all_filings_metadata()
                if not filings:
                    return "No filings in the knowledge base."
                outline = [f"**Knowledge base:** {len(filings)} filings"]
                for filing in filings:
                    outline.append(
                        f"- {filing.get('title')} | Filed: {filing.get('filing_date', 'N/A')}"
                        f" | Link: {filing.get('filing_link', 'N/A')}"
                    )
                return "\n".join(outline)
            except Exception as e:
                return f"Error retrieving filing outline: {str(e)}"

        # Resolve company name using vector store's existing method
        ticker = self.store._resolve_company_name(company_name)
        if not ticker:
            return not_found_message(company_name)

        try:
            filings = [
                f for f in self.store.get_all_filings_metadata() if f.get("ticker") == ticker
            ]
            if not filings:
                return f"No filings found for '{company_name}'"

            # Format the outline
            outline = []
            for filing in filings:
                outline.append(f"**Filing:** {filing.get('title')}")
                outline.append(f"**Filed:** {filing.get('filing_date', 'N/A')}")
                outline.append(f"**Link:** {filing.get('filing_link', 'N/A')}")
                outline.append("**Items:**")
                for section in filing.get("sections", []):
                    outline.append(f"Item {section['item_number']}: {section['title']}")
                outline.append("")

            return "\n".join(outline).strip()

        except Exception as e:
            return f"Error retrieving filing outline: {str(e)}"


class FinancialMetricTool(Tool):
    """Standard financial figures from XBRL (financial_facts.py), each cited with the
    table that prints it. The LLM gets one labelled line per period instead of a table."""

    def __init__(self, vector_store: VectorStore, facts: FinancialFactStore):
        self.store = vector_store
        self.facts = facts
        self.last_sources = []
        self.last_source_links = []
        self.last_source_texts = []
        self.last_source_urls = []  # None: keep the link, which highlights the figure as printed

    def get_tool_definition(self) -> Dict[str, Any]:
        return {
            "name": "get_financial_metric",
            "description": (
                "Exact standard financial figures from the XBRL data of a company's 10-K or 10-Q, "
                "with the period stated (latest period first, then comparatives). Use for total revenue, "
                "net income, operating income, diluted EPS, total assets, total liabilities, "
                "stockholders' equity, cash, long-term debt and operating cash flow. 'revenue' is total "
                "revenue: for retailers' net sales (excluding membership fees), segment or geographic "
                "figures, and anything else, use search_filings"
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "company_name": {
                        "type": "string",
                        "description": "Company name or ticker (e.g. 'Alphabet', 'MSFT', 'Tesla'). Omit it when the question is not about a specific company, to search all filings",
                    },
                    "metric": {"type": "string", "enum": list(METRICS)},
                    "form_type": {
                        "type": "string",
                        "enum": ["10-K", "10-Q"],
                        "description": "10-K for annual figures, 10-Q for the latest quarter",
                    },
                    "period": {
                        "type": "string",
                        "enum": ["annual", "quarter", "ytd"],
                        "description": "Default: annual for a 10-K, the quarter for a 10-Q; "
                        "ytd = six or nine months to date",
                    },
                },
                "required": ["company_name", "metric"],
            },
        }

    def execute(self, company_name: str, metric: str, form_type: Optional[str] = None,
                period: Optional[str] = None) -> str:
        if metric not in METRICS:
            return f"Unknown metric '{metric}'. Use search_filings for this figure."
        ticker = self.store._resolve_company_name(company_name)
        if not ticker:
            return not_found_message(company_name)
        facts = self.facts.lookup(ticker, metric, form_type=form_type, period=period)
        if not facts:
            return (f"No XBRL value for {metric} of {company_name}"
                    f"{' in the ' + form_type if form_type else ''}. Use search_filings instead.")
        lines = [format_fact(f) for f in facts]
        for fact in facts[:1]:  # cite the latest period's table (comparatives are in the same table)
            source, link = fact["citation"]["label"], fact["citation"]["url"]
            if (source, link) not in zip(self.last_sources, self.last_source_links):
                self.last_sources.append(source)
                self.last_source_links.append(link)
                self.last_source_texts.append("\n".join(lines))
                self.last_source_urls.append(None)
        lines.append("Only these periods are available. If the question asks for another period, "
                     "answer that it was not found in the filings.")
        return "\n".join(lines)


class ToolManager:
    """Manages available tools for the AI"""

    def __init__(self):
        self.tools = {}
        self.last_tool_calls = []  # Tool calls made while answering the current query

    def register_tool(self, tool: Tool):
        """Register any tool that implements the Tool interface"""
        tool_def = tool.get_tool_definition()
        tool_name = tool_def.get("name")
        if not tool_name:
            raise ValueError("Tool must have a 'name' in its definition")
        self.tools[tool_name] = tool

    def get_tool_definitions(self) -> list:
        """Get all tool definitions for Anthropic tool calling"""
        return [tool.get_tool_definition() for tool in self.tools.values()]

    def execute_tool(self, tool_name: str, **kwargs) -> str:
        """Execute a tool by name with given parameters"""
        logger.debug("Tool call: %s(%s)", tool_name, kwargs)
        self.last_tool_calls.append({"tool": tool_name, "args": dict(kwargs)})
        if tool_name not in self.tools:
            return f"Tool '{tool_name}' not found"

        return self.tools[tool_name].execute(**kwargs)

    def _last_pairs(self) -> list:
        """(source, link) of every tool that tracks sources, in tool order, without duplicates"""
        pairs = []
        for tool in self.tools.values():
            for pair in zip(getattr(tool, "last_sources", []) or [], getattr(tool, "last_source_links", []) or []):
                if pair not in pairs:
                    pairs.append(pair)
        return pairs

    def get_last_citations(self) -> list:
        """{label, link, text, url} of every source of the current query, without duplicates"""
        citations = []
        for tool in self.tools.values():
            columns = [getattr(tool, name, []) or [] for name in
                       ("last_sources", "last_source_links", "last_source_texts", "last_source_urls")]
            for label, link, text, url in zip(*columns):
                if not any(c["label"] == label and c["link"] == link for c in citations):
                    citations.append({"label": label, "link": link, "text": text, "url": url})
        return citations

    def get_last_sources(self) -> list:
        """Sources of the current query, from all tools (search and financial metrics)"""
        return [source for source, _ in self._last_pairs()]

    def get_last_source_links(self) -> list:
        """Links matching get_last_sources()"""
        return [link for _, link in self._last_pairs()]

    def reset_sources(self):
        """Reset sources from all tools that track sources"""
        for tool in self.tools.values():
            if hasattr(tool, "last_sources"):
                tool.last_sources = []
            if hasattr(tool, "last_source_links"):
                tool.last_source_links = []
            if hasattr(tool, "last_source_texts"):
                tool.last_source_texts = []
            if hasattr(tool, "last_source_urls"):
                tool.last_source_urls = []

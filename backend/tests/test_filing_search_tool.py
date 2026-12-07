import os
import sys
from unittest.mock import Mock, patch

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.conftest import ALPHABET_COMPANY, ALPHABET_PERIOD, ALPHABET_URL
from search_tools import FilingOutlineTool, FilingSearchTool, ToolManager
from vector_store import SearchResults

ALPHABET_10K = f"{ALPHABET_COMPANY} 10-K ({ALPHABET_PERIOD})"


def make_meta(company, form, period, item_number=None, section_title=None, **extra):
    """Metadata dict as stored on a FilingContent object in Weaviate"""
    meta = {
        "company": company,
        "form": form,
        "period_of_report": period,
        "item_number": item_number,
        "section_title": section_title,
        "filing_link": extra.pop("filing_link", ALPHABET_URL),
        "is_table": extra.pop("is_table", False),
        "chunk_index": extra.pop("chunk_index", 0),
    }
    meta.update(extra)
    return meta


class TestFilingSearchTool:
    """Test cases for FilingSearchTool"""

    def test_execute_successful_search(self, mock_vector_store, sample_search_results):
        """Test successful search with results"""
        # Setup
        mock_vector_store.search.return_value = sample_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("Google mission")

        # Assert
        assert f"[{ALPHABET_10K} - Item 1: Business]" in result
        assert f"[{ALPHABET_10K} - Item 1A: Risk Factors]" in result
        assert "Google's mission is to organize the world's information" in result
        assert "We face intense competition" in result

        # Verify vector store was called correctly
        mock_vector_store.search.assert_called_once_with(
            query="Google mission", company_name=None, form_type=None
        )

    def test_execute_with_company_filter(
        self, mock_vector_store, sample_search_results
    ):
        """Test search with company name filter"""
        # Setup
        mock_vector_store.search.return_value = sample_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("Google mission", company_name="Alphabet")

        # Assert
        assert ALPHABET_COMPANY in result
        mock_vector_store.search.assert_called_once_with(
            query="Google mission", company_name="Alphabet", form_type=None
        )

    def test_execute_with_form_type_filter(
        self, mock_vector_store, sample_search_results
    ):
        """Test search with form type filter"""
        # Setup
        mock_vector_store.search.return_value = sample_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("Google mission", form_type="10-K")

        # Assert
        assert ALPHABET_COMPANY in result
        mock_vector_store.search.assert_called_once_with(
            query="Google mission", company_name=None, form_type="10-K"
        )

    def test_execute_with_both_filters(self, mock_vector_store, sample_search_results):
        """Test search with both company and form type filters"""
        # Setup
        mock_vector_store.search.return_value = sample_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("Google mission", company_name="GOOGL", form_type="10-K")

        # Assert
        assert ALPHABET_COMPANY in result
        mock_vector_store.search.assert_called_once_with(
            query="Google mission", company_name="GOOGL", form_type="10-K"
        )

    def test_execute_empty_results(self, mock_vector_store, empty_search_results):
        """Test handling of empty search results"""
        # Setup
        mock_vector_store.search.return_value = empty_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("nonexistent query")

        # Assert
        assert result == "No relevant content found."

    def test_execute_empty_results_with_filters(
        self, mock_vector_store, empty_search_results
    ):
        """Test empty results with filter information"""
        # Setup
        mock_vector_store.search.return_value = empty_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("data center capex", company_name="Microsoft", form_type="10-Q")

        # Assert
        expected = "No relevant content found for company 'Microsoft' in 10-Q filings."
        assert result == expected

    def test_execute_search_error(self, mock_vector_store, error_search_results):
        """Test handling of search errors"""
        # Setup
        mock_vector_store.search.return_value = error_search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("test query")

        # Assert
        assert result == "Search error: Weaviate connection failed"

    def test_execute_company_not_found(self, mock_vector_store):
        """Test that the vector store's 'no company' error is passed through"""
        # Setup
        mock_vector_store.search.return_value = SearchResults.empty(
            "No company found matching 'Initech'. It is not in the knowledge base."
        )
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("revenue", company_name="Initech")

        # Assert
        assert result == "No company found matching 'Initech'. It is not in the knowledge base."
        assert tool.last_sources == []

    def test_execute_max_results_zero_issue(self, mock_vector_store):
        """Test the critical MAX_RESULTS=0 issue"""
        # Setup - simulate the behavior when MAX_RESULTS=0 causes no results
        empty_results = SearchResults(documents=[], metadata=[], distances=[])
        mock_vector_store.search.return_value = empty_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("valid query about Google Cloud revenue")

        # Assert - this should return no content found due to MAX_RESULTS=0
        assert result == "No relevant content found."

        # This test demonstrates the bug: even with valid queries, we get no results
        # when MAX_RESULTS=0 because the vector store returns empty results

    def test_format_results_with_passage_links(self, mock_vector_store):
        """Test that passage links are built from the filing link and stored"""
        # Setup
        passage = "Google Cloud revenues increased driven by growth in AI infrastructure and Google Cloud Platform."
        search_results = SearchResults(
            documents=[passage],
            metadata=[
                make_meta(ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "7", "MD&A")
            ],
            distances=[0.9],
        )
        mock_vector_store.search.return_value = search_results

        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("Google Cloud revenue")

        # Assert
        assert f"[{ALPHABET_10K} - Item 7: MD&A]" in result
        assert passage in result

        # Link comes from the chunk metadata, no extra vector store lookup
        mock_vector_store.get_filing_link.assert_not_called()

        # Check that sources and links are tracked
        assert tool.last_sources == [f"{ALPHABET_10K}, Item 7"]
        assert len(tool.last_source_links) == 1
        link = tool.last_source_links[0]
        assert link.startswith(ALPHABET_URL + "#:~:text=")
        # Text fragment: first and last 6 words of the passage
        assert "Google%20Cloud%20revenues%20increased%20driven%20by" in link
        assert link.endswith(",AI%20infrastructure%20and%20Google%20Cloud%20Platform.")

    def test_format_results_without_item_number(self, mock_vector_store):
        """Test formatting when item_number is None"""
        # Setup
        search_results = SearchResults(
            documents=["Cover page content"],
            metadata=[make_meta(ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD)],
            distances=[0.9],
        )  # No item_number
        mock_vector_store.search.return_value = search_results

        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("test query")

        # Assert - should not include Item in header
        assert f"[{ALPHABET_10K}]" in result
        assert "Item" not in result
        assert "Cover page content" in result

        # Check sources tracking
        assert tool.last_sources == [ALPHABET_10K]
        assert tool.last_source_links == [
            ALPHABET_URL + "#:~:text=Cover%20page%20content"
        ]

    def test_format_results_without_filing_link(self, mock_vector_store):
        """Test that a chunk without a filing link has no source link"""
        # Setup
        search_results = SearchResults(
            documents=["Some passage text"],
            metadata=[
                make_meta(
                    ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "7", "MD&A", filing_link=None
                )
            ],
            distances=[0.9],
        )
        mock_vector_store.search.return_value = search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        tool.execute("test query")

        # Assert - no URL means no link for the UI
        assert tool.last_source_links == [None]

    def test_format_results_table_chunk(self, mock_vector_store):
        """Test that table chunks are labelled as such in the sources"""
        # Setup
        table = "| | 2024 | 2025 |\n| --- | --- | --- |\n| Google Cloud | $43,229 | $58,692 |"
        search_results = SearchResults(
            documents=[table],
            metadata=[
                make_meta(
                    ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "7", "MD&A", is_table=True
                )
            ],
            distances=[0.9],
        )
        mock_vector_store.search.return_value = search_results
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("Google Cloud revenue table")

        # Assert
        assert "$58,692" in result
        assert tool.last_sources == [f"{ALPHABET_10K}, Item 7 (table)"]
        # Tables have no prose to anchor on: link opens the filing itself
        assert tool.last_source_links == [ALPHABET_URL]

    def test_get_tool_definition(self, mock_vector_store):
        """Test that tool definition is properly structured"""
        # Setup
        tool = FilingSearchTool(mock_vector_store)

        # Execute
        definition = tool.get_tool_definition()

        # Assert
        assert definition["name"] == "search_filings"
        assert "description" in definition
        assert "input_schema" in definition

        schema = definition["input_schema"]
        assert schema["type"] == "object"
        assert "query" in schema["properties"]
        assert "company_name" in schema["properties"]
        assert "form_type" in schema["properties"]
        assert schema["properties"]["form_type"]["enum"] == ["10-K", "10-Q"]
        assert schema["required"] == ["query"]

    def test_source_tracking_reset(self, mock_vector_store, sample_search_results):
        """Test that sources are properly tracked and can be reset"""
        # Setup
        tool = FilingSearchTool(mock_vector_store)
        manager = ToolManager()
        manager.register_tool(tool)
        mock_vector_store.search.return_value = sample_search_results

        # Execute first search
        tool.execute("first query")
        first_sources = tool.last_sources.copy()
        first_links = tool.last_source_links.copy()

        # Verify sources are tracked
        assert len(first_sources) > 0
        assert len(first_links) > 0

        # Execute second search with empty results
        mock_vector_store.search.return_value = SearchResults([], [], [])
        tool.execute("second query")

        # Sources accumulate within a query: an empty search does not clear them
        assert tool.last_sources == first_sources
        assert tool.last_source_links == first_links

        # Verify sources are cleared by reset_sources()
        manager.reset_sources()
        assert tool.last_sources == []
        assert tool.last_source_links == []

    def test_sources_accumulate_across_searches(self, mock_vector_store):
        """Test that sources from two searches (e.g. comparing two companies) are kept"""
        # Setup
        googl = SearchResults(
            documents=["Alphabet passage"],
            metadata=[make_meta(ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "7", "MD&A")],
            distances=[0.9],
        )
        msft_url = "https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm"
        msft = SearchResults(
            documents=["Microsoft passage"],
            metadata=[
                make_meta(
                    "Microsoft Corporation", "10-K", "2025-06-30", "7", "MD&A",
                    filing_link=msft_url,
                )
            ],
            distances=[0.9],
        )
        mock_vector_store.search.side_effect = [googl, msft, googl]
        tool = FilingSearchTool(mock_vector_store)

        # Execute: one search per company, then a repeat of the first
        tool.execute("cloud revenue", company_name="Alphabet")
        tool.execute("cloud revenue", company_name="Microsoft")
        tool.execute("cloud revenue", company_name="Alphabet")

        # Both companies kept, duplicates not repeated
        assert tool.last_sources == [
            f"{ALPHABET_10K}, Item 7",
            "Microsoft Corporation 10-K (2025-06-30), Item 7",
        ]
        assert tool.last_source_links[0].startswith(ALPHABET_URL)
        assert tool.last_source_links[1].startswith(msft_url)

    def test_multiple_documents_formatting(self, mock_vector_store):
        """Test formatting when multiple documents are returned"""
        # Setup
        msft_url = "https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm"
        multi_results = SearchResults(
            documents=[
                "First passage about Google Services",
                "Second passage about Google Cloud",
                "Third passage about Microsoft Azure",
            ],
            metadata=[
                make_meta(ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "1", "Business"),
                make_meta(ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "7", "MD&A", chunk_index=1),
                make_meta(
                    "Microsoft Corporation", "10-K", "2025-06-30", "7", "MD&A",
                    filing_link=msft_url,
                ),
            ],
            distances=[0.9, 0.8, 0.7],
        )
        mock_vector_store.search.return_value = multi_results

        tool = FilingSearchTool(mock_vector_store)

        # Execute
        result = tool.execute("test query")

        # Assert all documents are included
        assert f"[{ALPHABET_10K} - Item 1: Business]" in result
        assert f"[{ALPHABET_10K} - Item 7: MD&A]" in result
        assert "[Microsoft Corporation 10-K (2025-06-30) - Item 7: MD&A]" in result
        assert "First passage about Google Services" in result
        assert "Second passage about Google Cloud" in result
        assert "Third passage about Microsoft Azure" in result

        # Verify all sources are tracked
        expected_sources = [
            f"{ALPHABET_10K}, Item 1",
            f"{ALPHABET_10K}, Item 7",
            "Microsoft Corporation 10-K (2025-06-30), Item 7",
        ]
        expected_links = [
            ALPHABET_URL + "#:~:text=First%20passage%20about%20Google%20Services",
            ALPHABET_URL + "#:~:text=Second%20passage%20about%20Google%20Cloud",
            msft_url + "#:~:text=Third%20passage%20about%20Microsoft%20Azure",
        ]

        assert tool.last_sources == expected_sources
        assert tool.last_source_links == expected_links


class TestFilingOutlineTool:
    """Test cases for FilingOutlineTool"""

    def test_get_tool_definition(self, mock_vector_store):
        """Test that tool definition is properly structured"""
        definition = FilingOutlineTool(mock_vector_store).get_tool_definition()

        assert definition["name"] == "get_filing_outline"
        # company_name is optional: without it the tool lists all filings
        assert definition["input_schema"]["required"] == []
        assert "company_name" in definition["input_schema"]["properties"]

    def test_execute_without_company_lists_all_filings(self, mock_vector_store):
        """Test outline without a company lists every filing (no Items, to stay short)"""
        mock_vector_store.get_all_filings_metadata.return_value = [
            {"ticker": "AMZN", "title": "Amazon 10-K (2025-12-31)", "filing_date": "2026-02-06",
             "filing_link": "https://www.sec.gov/amzn-10k.htm",
             "sections": [{"item_number": "1", "title": "Business"}]},
            {"ticker": "GOOGL", "title": ALPHABET_10K, "filing_date": "2026-02-05",
             "filing_link": ALPHABET_URL,
             "sections": [{"item_number": "1", "title": "Business"}]},
        ]
        tool = FilingOutlineTool(mock_vector_store)

        result = tool.execute()

        mock_vector_store._resolve_company_name.assert_not_called()
        assert "2 filings" in result
        assert "Amazon 10-K (2025-12-31)" in result
        assert ALPHABET_10K in result
        assert "2026-02-05" in result
        assert ALPHABET_URL in result
        assert "Item 1: Business" not in result

    def test_placeholder_company_lists_all_filings(self, mock_vector_store):
        tool = FilingOutlineTool(mock_vector_store)

        result = tool.execute("all")

        mock_vector_store._resolve_company_name.assert_not_called()
        assert "filings" in result and "No company found" not in result

    def test_search_tool_says_when_to_omit_the_company(self, mock_vector_store):
        definition = FilingSearchTool(mock_vector_store).get_tool_definition()
        assert "Omit" in definition["input_schema"]["properties"]["company_name"]["description"]

    def test_execute_outline(self, mock_vector_store):
        """Test outline lists the company's filings and their Items"""
        tool = FilingOutlineTool(mock_vector_store)

        result = tool.execute("Alphabet")

        mock_vector_store._resolve_company_name.assert_called_once_with("Alphabet")
        assert f"**Filing:** {ALPHABET_10K}" in result
        assert "**Filed:** 2026-02-05" in result
        assert f"**Link:** {ALPHABET_URL}" in result
        assert "Item 1: Business" in result
        assert "Item 1A: Risk Factors" in result

    def test_execute_company_not_found(self, mock_vector_store):
        """Test outline when the company cannot be resolved"""
        mock_vector_store._resolve_company_name.return_value = None
        tool = FilingOutlineTool(mock_vector_store)

        assert tool.execute("Initech") == "No company found matching 'Initech'. It is not in the knowledge base."

    def test_execute_no_filings_for_company(self, mock_vector_store):
        """Test outline when the resolved ticker has no filings in the catalog"""
        mock_vector_store._resolve_company_name.return_value = "MSFT"
        tool = FilingOutlineTool(mock_vector_store)

        assert tool.execute("Microsoft") == "No filings found for 'Microsoft'"

    def test_execute_error(self, mock_vector_store):
        """Test outline when reading the catalog fails"""
        mock_vector_store.get_all_filings_metadata.side_effect = Exception("boom")
        tool = FilingOutlineTool(mock_vector_store)

        assert tool.execute("Alphabet") == "Error retrieving filing outline: boom"


class TestCitationsForVerification:
    """The answer verifier needs each source's passage text and the filing URL to re-anchor its link"""

    def test_search_records_passage_text_and_filing_url(self, mock_vector_store):
        doc = "| /s/ John Ternus | Chief Executive Officer |"
        mock_vector_store.search.return_value = SearchResults(
            documents=[doc], metadata=[make_meta(ALPHABET_COMPANY, "10-K", ALPHABET_PERIOD, "16", "Signatures", is_table=True)],
            distances=[0.5])
        tool = FilingSearchTool(mock_vector_store)
        tool.execute("CEO")
        assert tool.last_source_texts == [doc]
        assert tool.last_source_urls == [ALPHABET_URL]

    def test_manager_merges_tools_and_resets(self, mock_vector_store):
        tool = FilingSearchTool(mock_vector_store)
        tool.last_sources, tool.last_source_links = ["A", "A", "B"], ["a#1", "a#1", "b"]
        tool.last_source_texts, tool.last_source_urls = ["ta", "ta", "tb"], ["a", "a", None]
        manager = ToolManager()
        manager.register_tool(tool)
        assert manager.get_last_citations() == [
            {"label": "A", "link": "a#1", "text": "ta", "url": "a"},
            {"label": "B", "link": "b", "text": "tb", "url": None},
        ]
        manager.reset_sources()
        assert manager.get_last_citations() == []
        assert tool.last_source_texts == [] and tool.last_source_urls == []

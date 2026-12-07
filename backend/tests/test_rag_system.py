import os
import sys
from unittest.mock import MagicMock, Mock, patch

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Filing, FilingChunk, Section
from rag_system import RAGSystem

ALPHABET_ACCESSION = "0001652044-26-000018"
ALPHABET_URL = "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm"
ALPHABET_SOURCE = "Alphabet Inc. (Class A) 10-K (2025-12-31), Item 7"


def make_filing(ticker, company, form, period, accession):
    """Minimal Filing for folder-loading tests"""
    return Filing(
        filing_id=accession,
        ticker=ticker,
        company=company,
        form=form,
        period_of_report=period,
    )


def make_chunk(filing, text, index=0):
    """Minimal FilingChunk belonging to a filing"""
    return FilingChunk(
        content=text,
        raw_text=text,
        filing_id=filing.filing_id,
        ticker=filing.ticker,
        company=filing.company,
        form=filing.form,
        period_of_report=filing.period_of_report,
        chunk_index=index,
    )


def write_filing_files(folder, ticker, form, period, accession):
    """Create <folder>/<TICKER>/<FORM>_<PERIOD>_<ACCESSION>.md (+ metadata .json)"""
    ticker_dir = folder / ticker
    ticker_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{form}_{period}_{accession}"
    md_path = ticker_dir / f"{stem}.md"
    md_path.write_text("# Filing\n")
    (ticker_dir / f"{stem}.json").write_text("{}")
    return str(md_path)


class TestRAGSystem:
    """Test cases for RAGSystem end-to-end integration"""

    def test_init_with_proper_config(self, test_config):
        """Test RAGSystem initialization with proper configuration"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            rag_system = RAGSystem(test_config)

            # Verify components are initialized
            assert rag_system.config == test_config
            assert rag_system.document_processor is not None
            assert rag_system.vector_store is not None
            assert rag_system.ai_generator is not None
            assert rag_system.session_manager is not None
            assert rag_system.tool_manager is not None
            assert rag_system.search_tool is not None
            assert rag_system.outline_tool is not None

    def test_init_passes_config_to_components(self, test_config):
        """Test RAGSystem wires config values into each component"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc_proc,
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager") as mock_session,
        ):

            RAGSystem(test_config)

            mock_doc_proc.assert_called_once_with(1500, 200)
            mock_vector_store.assert_called_once_with(
                "localhost",
                8080,
                50051,
                "BAAI/bge-base-en-v1.5",
                5,
                0.5,
                test_config.EMBEDDING_QUERY_PREFIX,
                rerank_model=test_config.RERANK_MODEL or None,
                rerank_candidates=test_config.RERANK_CANDIDATES,
            )
            mock_ai_gen.assert_called_once_with("test-api-key", "claude-sonnet-5-5")
            mock_session.assert_called_once_with(2)

    def test_init_passes_rerank_settings(self, test_config):
        """RERANK_MODEL / RERANK_CANDIDATES reach the VectorStore"""
        test_config.RERANK_MODEL = "BAAI/bge-reranker-base"
        test_config.RERANK_CANDIDATES = 25
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):
            RAGSystem(test_config)

            kwargs = mock_vector_store.call_args.kwargs
            assert kwargs["rerank_model"] == "BAAI/bge-reranker-base"
            assert kwargs["rerank_candidates"] == 25

    def test_financial_metric_tool_registered_when_facts_exist(self, test_config, tmp_path):
        facts = tmp_path / "financial_facts.json"
        facts.write_text("[]")
        test_config.FINANCIAL_FACTS_PATH = str(facts)
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):
            rag_system = RAGSystem(test_config)
            assert "get_financial_metric" in rag_system.tool_manager.tools

    def test_no_financial_metric_tool_without_facts(self, test_config, tmp_path):
        test_config.FINANCIAL_FACTS_PATH = str(tmp_path / "missing.json")
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):
            rag_system = RAGSystem(test_config)
            assert "get_financial_metric" not in rag_system.tool_manager.tools

    def test_init_with_broken_config(self, broken_config):
        """Test RAGSystem initialization with broken MAX_RESULTS=0 config"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            rag_system = RAGSystem(broken_config)

            # Verify VectorStore was initialized with broken config
            mock_vector_store.assert_called_once_with(
                broken_config.WEAVIATE_HOST,
                broken_config.WEAVIATE_PORT,
                broken_config.WEAVIATE_GRPC_PORT,
                broken_config.EMBEDDING_MODEL,
                0,  # This is the broken MAX_RESULTS=0 value
                broken_config.HYBRID_ALPHA,
                broken_config.EMBEDDING_QUERY_PREFIX,
                rerank_model=broken_config.RERANK_MODEL or None,
                rerank_candidates=broken_config.RERANK_CANDIDATES,
            )

    def test_query_successful_with_tool_use(self, test_config):
        """Test successful query processing with tool usage"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager") as mock_session,
        ):

            # Setup mocks
            mock_ai_gen.return_value.generate_response.return_value = (
                "Google Cloud revenues were $58,692 million in fiscal year 2025."
            )
            mock_session.return_value.get_conversation_history.return_value = None

            rag_system = RAGSystem(test_config)

            # Mock tool manager to return sources
            rag_system.tool_manager.get_last_sources = Mock(
                return_value=[ALPHABET_SOURCE]
            )
            rag_system.tool_manager.get_last_source_links = Mock(
                return_value=[ALPHABET_URL]
            )

            # Execute query
            response, sources, source_links = rag_system.query(
                "What was Google Cloud revenue in 2025?"
            )

            # Assert
            assert (
                response
                == "Google Cloud revenues were $58,692 million in fiscal year 2025."
            )
            assert sources == [ALPHABET_SOURCE]
            assert source_links == [ALPHABET_URL]

            # Verify AI generator was called with tools
            mock_ai_gen.return_value.generate_response.assert_called_once()
            call_args = mock_ai_gen.return_value.generate_response.call_args[1]
            assert "tools" in call_args
            assert "tool_manager" in call_args

    def test_query_with_session_history(self, test_config):
        """Test query processing with conversation history"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager") as mock_session,
        ):

            # Setup mocks
            mock_ai_gen.return_value.generate_response.return_value = (
                "Follow-up response."
            )
            mock_session.return_value.get_conversation_history.return_value = (
                "Previous conversation"
            )

            rag_system = RAGSystem(test_config)
            rag_system.tool_manager.get_last_sources = Mock(return_value=[])
            rag_system.tool_manager.get_last_source_links = Mock(return_value=[])

            # Execute query with session
            response, sources, source_links = rag_system.query(
                "Follow up question", session_id="session123"
            )

            # Assert
            assert response == "Follow-up response."

            # Verify session history was used
            mock_session.return_value.get_conversation_history.assert_called_once_with(
                "session123"
            )
            call_args = mock_ai_gen.return_value.generate_response.call_args[1]
            assert call_args["conversation_history"] == "Previous conversation"

            # Verify session was updated with the user's question (not the prompt)
            mock_session.return_value.add_exchange.assert_called_once_with(
                "session123",
                "Follow up question",
                "Follow-up response.",
            )

    def test_query_failed_scenario_max_results_zero(self, broken_config):
        """Test the 'query failed' scenario due to MAX_RESULTS=0"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager"),
        ):

            # Setup broken vector store that returns empty results due to MAX_RESULTS=0
            mock_vector_store_instance = Mock()
            mock_vector_store.return_value = mock_vector_store_instance

            # Mock AI generator response when tools return no content
            mock_ai_gen.return_value.generate_response.return_value = (
                "I couldn't find that in the available filings."
            )

            rag_system = RAGSystem(broken_config)

            # Mock tool manager to simulate no results found (due to MAX_RESULTS=0)
            rag_system.tool_manager.get_last_sources = Mock(return_value=[])
            rag_system.tool_manager.get_last_source_links = Mock(return_value=[])

            # Execute query that should find content but doesn't due to config issue
            response, sources, source_links = rag_system.query(
                "What risks does Alphabet disclose?"
            )

            # Assert we get an unhelpful response due to the configuration bug
            assert "couldn't find" in response.lower() or "no" in response.lower()
            assert sources == []
            assert source_links == []

            # This demonstrates the "query failed" behavior

    def test_query_with_no_session(self, test_config):
        """Test query processing without session ID"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager") as mock_session,
        ):

            mock_ai_gen.return_value.generate_response.return_value = (
                "Response without session."
            )

            rag_system = RAGSystem(test_config)
            rag_system.tool_manager.get_last_sources = Mock(return_value=[])
            rag_system.tool_manager.get_last_source_links = Mock(return_value=[])

            # Execute query without session
            response, sources, source_links = rag_system.query(
                "What is free cash flow?"
            )

            # Assert
            assert response == "Response without session."

            # Verify no session operations were called
            mock_session.return_value.get_conversation_history.assert_not_called()
            mock_session.return_value.add_exchange.assert_not_called()

    def test_add_filing_document_success(self, test_config, sample_filing):
        """Test adding a single filing document"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc_proc,
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            # Setup mocks
            mock_chunks = [
                make_chunk(sample_filing, "chunk1", 0),
                make_chunk(sample_filing, "chunk2", 1),
            ]
            mock_doc_proc.return_value.process_filing_document.return_value = (
                sample_filing,
                mock_chunks,
            )

            # Record call order across both vector store methods
            calls = []
            store = mock_vector_store.return_value
            store.add_filing_content.side_effect = lambda c: calls.append("content")
            store.add_filing_metadata.side_effect = lambda f: calls.append("metadata")

            rag_system = RAGSystem(test_config)

            # Execute
            path = f"/data/sec_filings/GOOGL/10-K_2025-12-31_{ALPHABET_ACCESSION}.md"
            filing, chunk_count = rag_system.add_filing_document(path)

            # Assert
            assert filing == sample_filing
            assert chunk_count == 2

            # Verify document was processed
            mock_doc_proc.return_value.process_filing_document.assert_called_once_with(
                path
            )

            # Verify data was added to vector store
            store.add_filing_metadata.assert_called_once_with(sample_filing)
            store.add_filing_content.assert_called_once_with(mock_chunks)

            # Metadata is added last, so a filing only counts as loaded when
            # all of its chunks are stored
            assert calls == ["content", "metadata"]

    def test_add_filing_document_error(self, test_config):
        """Test error handling when document processing fails"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc_proc,
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            # Setup mock to raise exception
            mock_doc_proc.return_value.process_filing_document.side_effect = Exception(
                "Processing failed"
            )

            rag_system = RAGSystem(test_config)

            # Execute
            filing, chunk_count = rag_system.add_filing_document(
                "/path/to/bad_filing.md"
            )

            # Assert error handling
            assert filing is None
            assert chunk_count == 0
            mock_vector_store.return_value.add_filing_metadata.assert_not_called()

    def test_add_filing_folder_success(self, test_config, tmp_path):
        """Test adding multiple filing documents from folder"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc_proc,
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            # Setup folder: <folder>/<TICKER>/*.md, plus files that must be ignored
            write_filing_files(tmp_path, "AAPL", "10-K", "2025-09-27", "0000320193-25-000079")
            write_filing_files(tmp_path, "GOOGL", "10-K", "2025-12-31", ALPHABET_ACCESSION)
            write_filing_files(tmp_path, "MSFT", "10-Q", "2026-09-30", "0000950170-26-000123")
            (tmp_path / "README.md").write_text("not a filing")  # Not in a ticker folder
            (tmp_path / "GOOGL" / "notes.txt").write_text("not markdown")

            mock_vector_store.return_value.get_existing_filing_ids.return_value = []

            # Mock document processing
            filings = [
                make_filing("AAPL", "Apple Inc.", "10-K", "2025-09-27", "0000320193-25-000079"),
                make_filing("GOOGL", "Alphabet Inc. (Class A)", "10-K", "2025-12-31", ALPHABET_ACCESSION),
                make_filing("MSFT", "Microsoft Corporation", "10-Q", "2026-09-30", "0000950170-26-000123"),
            ]
            chunks = [
                [make_chunk(filings[0], "a1")],
                [make_chunk(filings[1], "g1"), make_chunk(filings[1], "g2", 1)],
                [make_chunk(filings[2], "m1")],
            ]

            mock_doc_proc.return_value.process_filing_document.side_effect = list(
                zip(filings, chunks)
            )

            rag_system = RAGSystem(test_config)

            # Execute
            total_filings, total_chunks = rag_system.add_filing_folder(
                str(tmp_path), clear_existing=False
            )

            # Assert
            assert total_filings == 3
            assert total_chunks == 4

            # Verify only <TICKER>/*.md files were processed, in sorted order
            processed = [
                os.path.relpath(c.args[0], tmp_path)
                for c in mock_doc_proc.return_value.process_filing_document.call_args_list
            ]
            assert processed == [
                os.path.join("AAPL", "10-K_2025-09-27_0000320193-25-000079.md"),
                os.path.join("GOOGL", f"10-K_2025-12-31_{ALPHABET_ACCESSION}.md"),
                os.path.join("MSFT", "10-Q_2026-09-30_0000950170-26-000123.md"),
            ]

    def test_add_filing_folder_with_clear_existing(self, test_config, tmp_path):
        """Test adding filings with clear_existing=True"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            mock_vector_store.return_value.get_existing_filing_ids.return_value = []

            rag_system = RAGSystem(test_config)

            # Execute with clear_existing=True
            rag_system.add_filing_folder(str(tmp_path), clear_existing=True)

            # Verify data was cleared
            mock_vector_store.return_value.clear_all_data.assert_called_once()

    def test_add_filing_folder_skip_existing(self, test_config, tmp_path):
        """Test that existing filings (by accession number) are skipped"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc_proc,
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            write_filing_files(tmp_path, "GOOGL", "10-K", "2025-12-31", ALPHABET_ACCESSION)

            # Mock existing filing IDs
            mock_vector_store.return_value.get_existing_filing_ids.return_value = [
                ALPHABET_ACCESSION
            ]

            rag_system = RAGSystem(test_config)

            # Execute
            total_filings, total_chunks = rag_system.add_filing_folder(str(tmp_path))

            # Assert no filings were added (because it was existing)
            assert total_filings == 0
            assert total_chunks == 0

            # Existing filing is skipped before it is even parsed
            mock_doc_proc.return_value.process_filing_document.assert_not_called()

            # Verify add methods were not called
            mock_vector_store.return_value.add_filing_metadata.assert_not_called()
            mock_vector_store.return_value.add_filing_content.assert_not_called()

    def test_add_filing_folder_partial_failure(self, test_config, tmp_path):
        """Test that one failing filing does not stop the others from loading"""
        with (
            patch("rag_system.DocumentProcessor") as mock_doc_proc,
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            write_filing_files(tmp_path, "AAPL", "10-K", "2025-09-27", "0000320193-25-000079")
            write_filing_files(tmp_path, "GOOGL", "10-K", "2025-12-31", ALPHABET_ACCESSION)
            mock_vector_store.return_value.get_existing_filing_ids.return_value = []

            googl = make_filing("GOOGL", "Alphabet Inc. (Class A)", "10-K", "2025-12-31", ALPHABET_ACCESSION)
            mock_doc_proc.return_value.process_filing_document.side_effect = [
                Exception("Malformed metadata JSON"),
                (googl, [make_chunk(googl, "g1")]),
            ]

            rag_system = RAGSystem(test_config)

            total_filings, total_chunks = rag_system.add_filing_folder(str(tmp_path))

            assert total_filings == 1
            assert total_chunks == 1
            mock_vector_store.return_value.add_filing_metadata.assert_called_once_with(
                googl
            )

    def test_add_filing_folder_nonexistent(self, test_config):
        """Test handling of nonexistent folder"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
            patch("os.path.exists") as mock_exists,
        ):

            mock_exists.return_value = False

            rag_system = RAGSystem(test_config)

            # Execute
            total_filings, total_chunks = rag_system.add_filing_folder(
                "/nonexistent/path"
            )

            # Assert
            assert total_filings == 0
            assert total_chunks == 0

    def test_get_filing_analytics(self, test_config):
        """Test filing analytics retrieval"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            # Setup mocks
            mock_vector_store.return_value.get_all_filings_metadata.return_value = [
                {"title": "Alphabet Inc. (Class A) 10-K (2025-12-31)"},
                {"title": "Alphabet Inc. (Class A) 10-Q (2026-09-30)"},
                {"title": "Apple Inc. 10-K (2025-09-27)"},
                {"title": "Microsoft Corporation 10-K (2025-06-30)"},
                {"title": "Microsoft Corporation 10-Q (2026-09-30)"},
            ]
            mock_vector_store.return_value.get_chunk_count.return_value = 4321

            rag_system = RAGSystem(test_config)

            # Execute
            analytics = rag_system.get_filing_analytics()

            # Assert
            assert analytics["total_filings"] == 5
            assert analytics["total_chunks"] == 4321
            assert len(analytics["filing_titles"]) == 5
            assert "Apple Inc. 10-K (2025-09-27)" in analytics["filing_titles"]

    def test_tool_registration(self, test_config):
        """Test that tools are properly registered with tool manager"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator"),
            patch("rag_system.SessionManager"),
        ):

            rag_system = RAGSystem(test_config)

            # Verify tools are registered
            tool_definitions = rag_system.tool_manager.get_tool_definitions()
            tool_names = [tool["name"] for tool in tool_definitions]

            assert "search_filings" in tool_names
            assert "get_filing_outline" in tool_names

    def test_source_tracking_and_reset(self, test_config):
        """Test that sources are properly tracked and reset after queries"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager"),
        ):

            mock_ai_gen.return_value.generate_response.return_value = "Test response"

            rag_system = RAGSystem(test_config)

            # Mock tool manager methods
            rag_system.tool_manager.get_last_sources = Mock(
                return_value=[ALPHABET_SOURCE]
            )
            rag_system.tool_manager.get_last_source_links = Mock(
                return_value=[ALPHABET_URL]
            )
            rag_system.tool_manager.reset_sources = Mock()

            # Execute query
            response, sources, source_links = rag_system.query("Test query")

            # Assert sources were retrieved
            assert sources == [ALPHABET_SOURCE]
            assert source_links == [ALPHABET_URL]

            # Verify sources were reset after retrieval
            rag_system.tool_manager.reset_sources.assert_called_once()

    def test_end_to_end_query_flow_integration(self, test_config):
        """Test complete end-to-end query processing flow"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore"),
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager") as mock_session,
        ):

            # Setup comprehensive mocks
            mock_session.return_value.create_session.return_value = "new_session_123"
            mock_session.return_value.get_conversation_history.return_value = None
            mock_ai_gen.return_value.generate_response.return_value = (
                "Comprehensive answer based on the 10-K."
            )

            rag_system = RAGSystem(test_config)
            rag_system.tool_manager.get_last_sources = Mock(
                return_value=[ALPHABET_SOURCE]
            )
            rag_system.tool_manager.get_last_source_links = Mock(
                return_value=[ALPHABET_URL]
            )

            # Execute complete flow
            response, sources, source_links = rag_system.query(
                "Explain Item 7 of Alphabet's 10-K"
            )

            # Assert complete response
            assert "Comprehensive answer" in response
            assert sources == [ALPHABET_SOURCE]
            assert source_links == [ALPHABET_URL]

            # Verify AI was called with proper parameters
            call_args = mock_ai_gen.return_value.generate_response.call_args[1]
            assert (
                call_args["query"]
                == "Answer this question about companies' SEC filings: Explain Item 7 of Alphabet's 10-K"
            )
            assert "tools" in call_args
            assert "tool_manager" in call_args

    def test_end_to_end_query_with_real_tools(self, test_config, sample_search_results):
        """Test query flow through the real ToolManager / FilingSearchTool"""
        with (
            patch("rag_system.DocumentProcessor"),
            patch("rag_system.VectorStore") as mock_vector_store,
            patch("rag_system.AIGenerator") as mock_ai_gen,
            patch("rag_system.SessionManager"),
        ):

            mock_vector_store.return_value.search.return_value = sample_search_results

            rag_system = RAGSystem(test_config)

            # Simulate Claude calling the search tool during generation
            def fake_generate(query, conversation_history, tools, tool_manager):
                tool_manager.execute_tool("search_filings", query="mission", company_name="GOOGL")
                return "Alphabet's mission is to organize the world's information."

            mock_ai_gen.return_value.generate_response.side_effect = fake_generate

            response, sources, source_links = rag_system.query("What is Alphabet's mission?")

            assert sources == [
                "Alphabet Inc. (Class A) 10-K (2025-12-31), Item 1",
                "Alphabet Inc. (Class A) 10-K (2025-12-31), Item 1A",
            ]
            assert all(link.startswith(ALPHABET_URL + "#:~:text=") for link in source_links)

            # Sources are reset for the next query
            assert rag_system.tool_manager.get_last_sources() == []


def test_local_provider_uses_local_generator(test_config):
    test_config.LLM_PROVIDER = "local"
    test_config.LOCAL_LLM_BASE_URL = "http://localhost:11434/v1"
    test_config.LOCAL_LLM_MODEL = "qwen3:8b"
    test_config.LOCAL_LLM_REASONING_EFFORT = None
    with (
        patch("rag_system.DocumentProcessor"),
        patch("rag_system.VectorStore"),
        patch("rag_system.AIGenerator") as mock_claude,
        patch("rag_system.LocalAIGenerator") as mock_local,
        patch("rag_system.SessionManager"),
    ):
        rag = RAGSystem(test_config)

    mock_local.assert_called_once_with("http://localhost:11434/v1", "qwen3:8b", reasoning_effort=None)
    mock_claude.assert_not_called()
    assert rag.ai_generator is mock_local.return_value

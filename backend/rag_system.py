import glob
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

from ai_generator import AIGenerator, LocalAIGenerator
from citation import quote_fragment
from document_processor import DocumentProcessor
from models import Filing, FilingChunk, Section
from financial_facts import FinancialFactStore
from search_tools import FilingOutlineTool, FilingSearchTool, FinancialMetricTool, ToolManager

logger = logging.getLogger(__name__)

UNSUPPORTED_ANSWER = ("I couldn't find support for this in the available filings, "
                      "so I can't answer it.")
from session_manager import SessionManager
from vector_store import VectorStore


class RAGSystem:
    """Main orchestrator for the Retrieval-Augmented Generation system"""

    def __init__(self, config):
        self.config = config

        # Initialize core components
        self.document_processor = DocumentProcessor(
            config.CHUNK_SIZE, config.CHUNK_OVERLAP
        )
        self.vector_store = VectorStore(
            config.WEAVIATE_HOST,
            config.WEAVIATE_PORT,
            config.WEAVIATE_GRPC_PORT,
            config.EMBEDDING_MODEL,
            config.MAX_RESULTS,
            config.HYBRID_ALPHA,
            config.EMBEDDING_QUERY_PREFIX,
            rerank_model=config.RERANK_MODEL or None,
            rerank_candidates=config.RERANK_CANDIDATES,
        )
        if config.LLM_PROVIDER == "local":
            self.ai_generator = LocalAIGenerator(
                config.LOCAL_LLM_BASE_URL,
                config.LOCAL_LLM_MODEL,
                reasoning_effort=config.LOCAL_LLM_REASONING_EFFORT,
            )
        else:
            self.ai_generator = AIGenerator(
                config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL
            )
        self.session_manager = SessionManager(config.MAX_HISTORY)
        self.last_verification = None

        # Initialize search tools
        self.tool_manager = ToolManager()
        self.search_tool = FilingSearchTool(self.vector_store)
        self.outline_tool = FilingOutlineTool(self.vector_store)
        self.tool_manager.register_tool(self.search_tool)
        self.tool_manager.register_tool(self.outline_tool)
        self.metric_tool = None
        if config.FINANCIAL_FACTS_PATH and os.path.isfile(config.FINANCIAL_FACTS_PATH):
            facts = FinancialFactStore.from_file(config.FINANCIAL_FACTS_PATH)
            self.metric_tool = FinancialMetricTool(self.vector_store, facts)
            self.tool_manager.register_tool(self.metric_tool)

    def add_filing_document(self, file_path: str) -> Tuple[Filing, int]:
        """
        Add a single filing to the knowledge base.

        Args:
            file_path: Path to the filing Markdown (with a sibling metadata .json)

        Returns:
            Tuple of (Filing object, number of chunks created)
        """
        try:
            # Process the document
            filing, filing_chunks = self.document_processor.process_filing_document(
                file_path
            )

            # Add filing content chunks to vector store
            self.vector_store.add_filing_content(filing_chunks)

            # Add filing metadata last, so a filing counts as loaded only when
            # all of its chunks are stored
            self.vector_store.add_filing_metadata(filing)

            return filing, len(filing_chunks)
        except Exception as e:
            print(f"Error processing filing {file_path}: {e}")
            return None, 0

    def add_filing_folder(
        self, folder_path: str, clear_existing: bool = False
    ) -> Tuple[int, int]:
        """
        Add all filings from a folder laid out as <folder>/<TICKER>/<FORM>_<PERIOD>_<ACCESSION>.md

        Args:
            folder_path: Path to folder containing filings
            clear_existing: Whether to clear existing data first

        Returns:
            Tuple of (total filings added, total chunks created)
        """
        total_filings = 0
        total_chunks = 0

        # Clear existing data if requested
        if clear_existing:
            print("Clearing existing data for fresh rebuild...")
            self.vector_store.clear_all_data()

        if not os.path.exists(folder_path):
            print(f"Folder {folder_path} does not exist")
            return 0, 0

        # Get existing filing IDs to avoid re-processing
        existing_filing_ids = set(self.vector_store.get_existing_filing_ids())

        # Process each filing in the folder
        for file_path in sorted(glob.glob(os.path.join(folder_path, "*", "*.md"))):
            # The accession number (filing ID) is the last part of the file name
            filing_id = os.path.splitext(os.path.basename(file_path))[0].split("_")[-1]
            if filing_id in existing_filing_ids:
                continue

            try:
                filing, filing_chunks = self.add_filing_document(file_path)
                if filing:
                    total_filings += 1
                    total_chunks += filing_chunks
                    print(f"Added new filing: {filing.title} ({filing_chunks} chunks)")
                    existing_filing_ids.add(filing.filing_id)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")

        return total_filings, total_chunks

    def query(
        self, query: str, session_id: Optional[str] = None
    ) -> Tuple[str, List[str], List[str]]:
        """
        Process a user query using the RAG system with tool-based search.

        Args:
            query: User's question
            session_id: Optional session ID for conversation context

        Returns:
            Tuple of (response, sources list, source_links list)
        """
        # Create prompt for the AI with clear instructions
        prompt = f"""Answer this question about companies' SEC filings: {query}"""

        # Get conversation history if session exists
        history = None
        if session_id:
            history = self.session_manager.get_conversation_history(session_id)

        logger.debug("Query (session %s): %s", session_id, query)
        start = time.time()
        self.tool_manager.last_tool_calls = []  # keep only this query's tool calls

        # Generate response using AI with tools
        response = self.ai_generator.generate_response(
            query=prompt,
            conversation_history=history,
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager,
        )

        if self.config.VERIFY_ANSWERS:
            response, sources, source_links = self._verify(query, response)
        else:
            # Get sources and source links from the search tool
            sources = self.tool_manager.get_last_sources()
            source_links = self.tool_manager.get_last_source_links()

        logger.debug(
            "Answer in %.1fs after %d tool call(s), %d source(s): %s",
            time.time() - start, len(self.tool_manager.last_tool_calls), len(sources), response,
        )

        # Reset sources after retrieving them
        self.tool_manager.reset_sources()

        # Update conversation history
        if session_id:
            self.session_manager.add_exchange(session_id, query, response)

        # Return response with sources and links from tool searches
        return response, sources, source_links

    def _verify(self, question: str, answer: str) -> Tuple[str, List[str], List[str]]:
        """Check the answer against the passages it was based on (AIGenerator.verify).
        Unsupported: replaced by UNSUPPORTED_ANSWER, no sources. Supported: only the sources
        it uses, each linked to its quote where the quote is found in one line or table cell.
        An answer without sources (a refusal) is not checked; if the check fails, all
        sources are kept."""
        self.last_verification = None  # the verifier's verdict, for the evaluation
        citations = self.tool_manager.get_last_citations()
        if not citations:
            return answer, [], []
        verdict = self.ai_generator.verify(question, answer, [c["text"] for c in citations])
        self.last_verification = verdict
        logger.debug("Verification: %s", verdict)
        if verdict is None:
            return answer, [c["label"] for c in citations], [c["link"] for c in citations]
        if not verdict["supported"]:
            return UNSUPPORTED_ANSWER, [], []
        sources, links = [], []
        for n in verdict["sources"]:
            citation = citations[n - 1]
            link = citation["link"]
            fragment = quote_fragment(verdict["quotes"].get(n, ""), citation["text"])
            if citation["url"] and fragment:
                link = citation["url"] + fragment
            sources.append(citation["label"])
            links.append(link)
        return answer, sources, links

    def get_filing_analytics(self) -> Dict:
        """Get analytics about the filing catalog"""
        filings = self.vector_store.get_all_filings_metadata()
        return {
            "total_filings": len(filings),
            "total_chunks": self.vector_store.get_chunk_count(),
            "filing_titles": [f["title"] for f in filings],
        }

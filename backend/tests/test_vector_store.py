import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Filing, FilingChunk, Section
from tests.conftest import (
    ALPHABET_ACCESSION,
    ALPHABET_COMPANY,
    ALPHABET_PERIOD,
    ALPHABET_TICKER,
    ALPHABET_URL,
    make_weaviate_response,
)
from vector_store import (
    CATALOG_COLLECTION,
    CONTENT_COLLECTION,
    SearchResults,
    VectorStore,
    is_placeholder_company,
)
from weaviate.classes.query import Filter
from weaviate.util import generate_uuid5

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def make_vector_store(cfg):
    """Create a VectorStore from a Config (Weaviate / SentenceTransformer must be patched)"""
    return VectorStore(
        host=cfg.WEAVIATE_HOST,
        port=cfg.WEAVIATE_PORT,
        grpc_port=cfg.WEAVIATE_GRPC_PORT,
        embedding_model=cfg.EMBEDDING_MODEL,
        max_results=cfg.MAX_RESULTS,
        alpha=cfg.HYBRID_ALPHA,
        query_prefix=QUERY_PREFIX,
    )


def content_props(text="Sample passage", item_number="7"):
    """Properties of a FilingContent object as returned by Weaviate"""
    return {
        "content": f"{ALPHABET_COMPANY} 10-K Item {item_number}: {text}",
        "raw_text": text,
        "filing_id": ALPHABET_ACCESSION,
        "ticker": ALPHABET_TICKER,
        "company": ALPHABET_COMPANY,
        "form": "10-K",
        "period_of_report": ALPHABET_PERIOD,
        "item_number": item_number,
        "section_title": "MD&A",
        "filing_link": ALPHABET_URL,
        "is_table": False,
        "chunk_index": 0,
    }


def hybrid_kwargs(collection):
    """Keyword arguments of the single hybrid() call on a collection"""
    collection.query.hybrid.assert_called_once()
    return collection.query.hybrid.call_args.kwargs


class TestVectorStore:
    """Test cases for VectorStore"""

    def test_init_connects_to_weaviate(self, test_config, mock_weaviate):
        """Test VectorStore connects to local Weaviate and loads the embedding model"""
        vector_store = make_vector_store(test_config)

        mock_weaviate.weaviate.connect_to_local.assert_called_once_with(
            host="localhost", port=8080, grpc_port=50051
        )
        mock_weaviate.sentence_transformer.assert_called_once_with(
            "BAAI/bge-base-en-v1.5"
        )
        assert vector_store.filing_catalog is mock_weaviate.catalog
        assert vector_store.filing_content is mock_weaviate.content

        # Collections already exist: nothing is created
        mock_weaviate.client.collections.create.assert_not_called()

    def test_init_creates_missing_collections(self, test_config, mock_weaviate):
        """Test both collections are created (with self-provided vectors) when missing"""
        mock_weaviate.client.collections.exists.return_value = False

        make_vector_store(test_config)

        created = [
            c.kwargs["name"]
            for c in mock_weaviate.client.collections.create.call_args_list
        ]
        assert created == [CATALOG_COLLECTION, CONTENT_COLLECTION]
        for c in mock_weaviate.client.collections.create.call_args_list:
            assert "vector_config" in c.kwargs
            assert c.kwargs["properties"]

    def test_search_with_proper_max_results(self, test_config, mock_weaviate):
        """Test search with proper MAX_RESULTS setting"""
        # Setup mocks
        mock_weaviate.content.query.hybrid.return_value = make_weaviate_response(
            [content_props("Sample passage")]
        )

        # Create vector store with proper config (MAX_RESULTS=5)
        vector_store = make_vector_store(test_config)

        # Execute search
        result = vector_store.search("Google Cloud revenue")

        # Assert that the Weaviate hybrid query was called with proper limit
        kwargs = hybrid_kwargs(mock_weaviate.content)
        assert kwargs["query"] == "Google Cloud revenue"  # BM25 gets the raw query
        assert kwargs["limit"] == 5  # Should be 5, not 0
        assert kwargs["alpha"] == 0.5
        assert kwargs["query_properties"] == ["content"]
        assert kwargs["filters"] is None
        assert kwargs["vector"] == [1.0, 1.0, 1.0, 1.0]

        # Query embedding uses the BGE instruction prefix
        encoded_texts = mock_weaviate.embedder.encode.call_args.args[0]
        assert encoded_texts == [QUERY_PREFIX + "Google Cloud revenue"]
        assert mock_weaviate.embedder.encode.call_args.kwargs["normalize_embeddings"]

        # Verify results
        assert not result.is_empty()
        assert len(result.documents) == 1
        assert result.documents[0] == "Sample passage"

    def test_search_with_broken_max_results_zero(self, broken_config, mock_weaviate):
        """Test the critical MAX_RESULTS=0 issue"""
        # Setup mocks - simulate empty results when limit=0
        mock_weaviate.content.query.hybrid.return_value = make_weaviate_response([])

        # Create vector store with broken config (MAX_RESULTS=0)
        vector_store = make_vector_store(broken_config)

        # Execute search
        result = vector_store.search("valid query")

        # Assert that the hybrid query was called with limit=0
        assert hybrid_kwargs(mock_weaviate.content)["limit"] == 0  # This is the bug!

        # Verify that we get empty results even for valid queries
        assert result.is_empty()
        assert len(result.documents) == 0

        # This demonstrates the root cause of "query failed" responses

    def test_search_with_explicit_limit(self, test_config, mock_weaviate):
        """Test that an explicit limit overrides max_results"""
        vector_store = make_vector_store(test_config)

        vector_store.search("risk factors", limit=2)

        assert hybrid_kwargs(mock_weaviate.content)["limit"] == 2

    def test_search_with_company_filter(self, test_config, mock_weaviate):
        """Test search with company name filter"""
        # Mock filing catalog for company name resolution (exact ticker match)
        mock_weaviate.catalog.query.fetch_objects.return_value = make_weaviate_response(
            [{"ticker": ALPHABET_TICKER}]
        )

        # Mock content collection
        mock_weaviate.content.query.hybrid.return_value = make_weaviate_response(
            [content_props("Filtered content")]
        )

        vector_store = make_vector_store(test_config)

        # Execute search with company filter
        result = vector_store.search("cloud revenue", company_name="googl")

        # Assert company resolution was called with the upper-cased ticker
        fetch_kwargs = mock_weaviate.catalog.query.fetch_objects.call_args.kwargs
        assert fetch_kwargs["filters"] == Filter.by_property("ticker").equal("GOOGL")
        assert fetch_kwargs["limit"] == 1

        # Assert content search was called with proper filter
        kwargs = hybrid_kwargs(mock_weaviate.content)
        assert kwargs["filters"] == Filter.by_property("ticker").equal("GOOGL")
        assert kwargs["limit"] == 5

        assert not result.is_empty()
        assert result.documents[0] == "Filtered content"

    def test_search_with_form_type_filter(self, test_config, mock_weaviate):
        """Test search with form type filter"""
        vector_store = make_vector_store(test_config)

        # Execute search with form type filter (normalized to upper case)
        vector_store.search("liquidity", form_type="10-q")

        # Assert search was called with form filter and no company resolution
        kwargs = hybrid_kwargs(mock_weaviate.content)
        assert kwargs["filters"] == Filter.by_property("form").equal("10-Q")
        mock_weaviate.catalog.query.fetch_objects.assert_not_called()

    @pytest.mark.parametrize("name", ["any", " Any ", "ALL", "all companies", "any company", "n/a", "none", ""])
    def test_placeholder_company_searches_every_filing(self, test_config, mock_weaviate, name):
        """gen-01: Qwen passed company_name='any' for 'What is free cash flow?' and got
        'No company found matching any' instead of passages from all filings"""
        vector_store = make_vector_store(test_config)

        result = vector_store.search("definition of free cash flow", company_name=name, form_type="10-K")

        assert result.error is None
        mock_weaviate.catalog.query.fetch_objects.assert_not_called()
        mock_weaviate.catalog.query.hybrid.assert_not_called()
        assert hybrid_kwargs(mock_weaviate.content)["filters"] == Filter.by_property("form").equal("10-K")

    def test_search_with_both_filters(self, test_config, mock_weaviate):
        """Test search with both company and form type filters"""
        # Mock filing catalog
        mock_weaviate.catalog.query.fetch_objects.return_value = make_weaviate_response(
            [{"ticker": ALPHABET_TICKER}]
        )

        vector_store = make_vector_store(test_config)

        # Execute search with both filters
        vector_store.search("cloud revenue", company_name="GOOGL", form_type="10-K")

        # Assert content search was called with combined filter
        filters = hybrid_kwargs(mock_weaviate.content)["filters"]
        assert filters.filters == [
            Filter.by_property("ticker").equal("GOOGL"),
            Filter.by_property("form").equal("10-K"),
        ]

    def test_resolve_company_name_success(self, test_config, mock_weaviate):
        """Test successful company name resolution by exact ticker"""
        # Mock filing catalog with matching ticker
        mock_weaviate.catalog.query.fetch_objects.return_value = make_weaviate_response(
            [{"ticker": ALPHABET_TICKER}]
        )

        vector_store = make_vector_store(test_config)

        # Test company name resolution
        resolved = vector_store._resolve_company_name(" googl ")

        assert resolved == "GOOGL"
        # Exact match found: no fuzzy hybrid search needed
        mock_weaviate.catalog.query.hybrid.assert_not_called()

    def test_resolve_company_name_by_name(self, test_config, mock_weaviate):
        """Test company name resolution falls back to hybrid search on the catalog"""
        # No exact ticker match, but hybrid search finds Alphabet
        mock_weaviate.catalog.query.hybrid.return_value = make_weaviate_response(
            [{"ticker": ALPHABET_TICKER, "company": ALPHABET_COMPANY}]
        )

        vector_store = make_vector_store(test_config)

        resolved = vector_store._resolve_company_name("Alphabet")

        assert resolved == "GOOGL"
        kwargs = hybrid_kwargs(mock_weaviate.catalog)
        assert kwargs["query"] == "Alphabet"
        assert kwargs["limit"] == 1

    def test_resolve_rejects_closest_other_company(self, test_config, mock_weaviate):
        """'Baidu' is not in the knowledge base; the catalog's hybrid search still returns
        its closest company (Microsoft), whose filings were then reported as Baidu's"""
        mock_weaviate.catalog.query.hybrid.return_value = make_weaviate_response(
            [{"ticker": "MSFT", "company": "Microsoft"}]
        )
        vector_store = make_vector_store(test_config)

        assert vector_store._resolve_company_name("Baidu") is None

    @pytest.mark.parametrize("name,ticker,company", [
        ("Alphabet", "GOOGL", "Alphabet Inc. (Class A)"),
        ("Google", "GOOGL", "Alphabet Inc. (Class A)"),
        ("Meta Platforms, Inc.", "META", "Meta Platforms"),
        ("Eli Lilly", "LLY", "Lilly (Eli)"),
        ("JPMorgan", "JPM", "JPMorgan Chase"),
        ("Exxon", "XOM", "ExxonMobil"),
    ])
    def test_resolve_accepts_names_of_the_company(self, test_config, mock_weaviate, name, ticker, company):
        mock_weaviate.catalog.query.hybrid.return_value = make_weaviate_response(
            [{"ticker": ticker, "company": company}]
        )
        vector_store = make_vector_store(test_config)

        assert vector_store._resolve_company_name(name) == ticker

    def test_search_does_not_search_another_company(self, test_config, mock_weaviate):
        mock_weaviate.catalog.query.hybrid.return_value = make_weaviate_response(
            [{"ticker": "MSFT", "company": "Microsoft"}]
        )
        vector_store = make_vector_store(test_config)

        result = vector_store.search("net income 2025", company_name="Baidu")

        assert result.is_empty()
        assert "not in the knowledge base" in result.error
        mock_weaviate.content.query.hybrid.assert_not_called()

    def test_resolve_company_name_not_found(self, test_config, mock_weaviate):
        """Test company name resolution when company not found"""
        # Mock filing catalog with no results (fixture default)
        vector_store = make_vector_store(test_config)

        # Test company name resolution failure
        resolved = vector_store._resolve_company_name("Initech")

        assert resolved is None

    def test_resolve_company_name_error(self, test_config, mock_weaviate):
        """Test company name resolution when the catalog query fails"""
        mock_weaviate.catalog.query.fetch_objects.side_effect = Exception("gRPC down")

        vector_store = make_vector_store(test_config)

        assert vector_store._resolve_company_name("Alphabet") is None

    def test_search_company_not_found(self, test_config, mock_weaviate):
        """Test search when company name cannot be resolved"""
        vector_store = make_vector_store(test_config)

        # Execute search with nonexistent company
        result = vector_store.search("revenue", company_name="Initech")

        # Should return error result without searching content
        assert result.error == "No company found matching 'Initech'. It is not in the knowledge base."
        assert result.is_empty()
        mock_weaviate.content.query.hybrid.assert_not_called()

    def test_search_database_error(self, test_config, mock_weaviate):
        """Test search when database query fails"""
        mock_weaviate.content.query.hybrid.side_effect = Exception(
            "Weaviate connection failed"
        )

        vector_store = make_vector_store(test_config)

        # Execute search that will fail
        result = vector_store.search("test query")

        # Should return error result
        assert result.error == "Search error: Weaviate connection failed"
        assert result.is_empty()

    def test_build_filter_no_filters(self, test_config, mock_weaviate):
        """Test filter building with no filters"""
        vector_store = make_vector_store(test_config)

        assert vector_store._build_filter(None, None) is None

    def test_build_filter_company_only(self, test_config, mock_weaviate):
        """Test filter building with company (ticker) filter only"""
        vector_store = make_vector_store(test_config)

        filter_obj = vector_store._build_filter("GOOGL", None)
        assert filter_obj == Filter.by_property("ticker").equal("GOOGL")

    def test_build_filter_form_type_only(self, test_config, mock_weaviate):
        """Test filter building with form type filter only"""
        vector_store = make_vector_store(test_config)

        filter_obj = vector_store._build_filter(None, " 10-k ")
        assert filter_obj == Filter.by_property("form").equal("10-K")

    def test_build_filter_both(self, test_config, mock_weaviate):
        """Test filter building with both filters"""
        vector_store = make_vector_store(test_config)

        filter_obj = vector_store._build_filter("GOOGL", "10-Q")
        assert filter_obj.filters == [
            Filter.by_property("ticker").equal("GOOGL"),
            Filter.by_property("form").equal("10-Q"),
        ]

    def test_add_filing_metadata(self, test_config, mock_weaviate, sample_filing):
        """Test adding filing metadata to vector store"""
        vector_store = make_vector_store(test_config)

        # Add filing metadata
        vector_store.add_filing_metadata(sample_filing)

        # Verify filing catalog insert was called
        mock_weaviate.catalog.data.insert.assert_called_once()
        kwargs = mock_weaviate.catalog.data.insert.call_args.kwargs

        # Deterministic ID from the accession number (re-adding overwrites)
        assert kwargs["uuid"] == generate_uuid5(ALPHABET_ACCESSION)
        assert kwargs["vector"] == [1.0, 1.0, 1.0, 1.0]

        props = kwargs["properties"]
        assert props["filing_id"] == ALPHABET_ACCESSION
        assert props["title"] == sample_filing.title
        assert props["ticker"] == "GOOGL"
        assert props["company"] == sample_filing.company
        assert props["form"] == "10-K"
        assert props["period_of_report"] == "2025-12-31"
        assert props["filing_link"] == ALPHABET_URL
        assert props["section_count"] == len(sample_filing.sections)
        assert json.loads(props["sections_json"])[1] == {
            "item_number": "1A",
            "title": "Risk Factors",
        }

    def test_add_filing_content(self, test_config, mock_weaviate, sample_filing_chunks):
        """Test adding filing content chunks to vector store"""
        batch = MagicMock()
        mock_weaviate.content.batch.fixed_size.return_value.__enter__.return_value = batch
        mock_weaviate.content.batch.failed_objects = []

        vector_store = make_vector_store(test_config)

        # Add filing content
        vector_store.add_filing_content(sample_filing_chunks)

        # Passages are embedded without the query prefix
        encoded_texts = mock_weaviate.embedder.encode.call_args.args[0]
        assert encoded_texts == [c.content for c in sample_filing_chunks]

        # Verify one object was added per chunk
        assert batch.add_object.call_count == len(sample_filing_chunks)

        # Check first chunk
        first = batch.add_object.call_args_list[0].kwargs
        assert first["properties"]["content"] == sample_filing_chunks[0].content
        assert first["properties"]["raw_text"] == sample_filing_chunks[0].raw_text
        assert first["properties"]["ticker"] == "GOOGL"
        assert first["properties"]["item_number"] == sample_filing_chunks[0].item_number
        assert first["properties"]["filing_link"] == ALPHABET_URL
        assert first["uuid"] == generate_uuid5(f"{ALPHABET_ACCESSION}_0")

    def test_add_filing_content_empty(self, test_config, mock_weaviate):
        """Test adding no chunks is a no-op"""
        vector_store = make_vector_store(test_config)

        vector_store.add_filing_content([])

        mock_weaviate.embedder.encode.assert_not_called()
        mock_weaviate.content.batch.fixed_size.assert_not_called()

    def test_get_filing_link(self, test_config, mock_weaviate):
        """Test retrieving filing link"""
        mock_weaviate.catalog.query.fetch_object_by_id.return_value = SimpleNamespace(
            properties={"filing_link": ALPHABET_URL}
        )

        vector_store = make_vector_store(test_config)

        # Get filing link
        link = vector_store.get_filing_link(ALPHABET_ACCESSION)

        assert link == ALPHABET_URL
        mock_weaviate.catalog.query.fetch_object_by_id.assert_called_once_with(
            generate_uuid5(ALPHABET_ACCESSION)
        )

    def test_get_filing_link_missing(self, test_config, mock_weaviate):
        """Test retrieving the link of an unknown filing"""
        mock_weaviate.catalog.query.fetch_object_by_id.return_value = None

        vector_store = make_vector_store(test_config)

        assert vector_store.get_filing_link("0000000000-00-000000") is None

    def test_get_existing_filing_ids(self, test_config, mock_weaviate):
        """Test listing filing IDs already in the catalog"""
        mock_weaviate.catalog.iterator.return_value = iter(
            [
                SimpleNamespace(properties={"filing_id": ALPHABET_ACCESSION}),
                SimpleNamespace(properties={"filing_id": "0000950170-25-100235"}),
            ]
        )

        vector_store = make_vector_store(test_config)

        assert vector_store.get_existing_filing_ids() == [
            ALPHABET_ACCESSION,
            "0000950170-25-100235",
        ]

    def test_get_filing_and_chunk_count(self, test_config, mock_weaviate):
        """Test counts come from Weaviate aggregate queries"""
        mock_weaviate.catalog.aggregate.over_all.return_value = SimpleNamespace(
            total_count=10
        )
        mock_weaviate.content.aggregate.over_all.return_value = SimpleNamespace(
            total_count=4321
        )

        vector_store = make_vector_store(test_config)

        assert vector_store.get_filing_count() == 10
        assert vector_store.get_chunk_count() == 4321

    def test_get_chunk_count_error(self, test_config, mock_weaviate):
        """Test chunk count falls back to 0 when Weaviate fails"""
        mock_weaviate.content.aggregate.over_all.side_effect = Exception("down")

        vector_store = make_vector_store(test_config)

        assert vector_store.get_chunk_count() == 0

    def test_get_all_filings_metadata(self, test_config, mock_weaviate):
        """Test filings metadata is parsed (sections_json) and sorted by ticker, form"""
        sections = json.dumps([{"item_number": "1", "title": "Business"}])
        mock_weaviate.catalog.iterator.return_value = iter(
            [
                SimpleNamespace(
                    properties={"ticker": "MSFT", "form": "10-K", "title": "MSFT 10-K", "sections_json": sections}
                ),
                SimpleNamespace(
                    properties={"ticker": "GOOGL", "form": "10-Q", "title": "GOOGL 10-Q", "sections_json": sections}
                ),
                SimpleNamespace(
                    properties={"ticker": "GOOGL", "form": "10-K", "title": "GOOGL 10-K", "sections_json": sections}
                ),
            ]
        )

        vector_store = make_vector_store(test_config)

        filings = vector_store.get_all_filings_metadata()

        assert [f["title"] for f in filings] == ["GOOGL 10-K", "GOOGL 10-Q", "MSFT 10-K"]
        assert filings[0]["sections"] == [{"item_number": "1", "title": "Business"}]
        assert "sections_json" not in filings[0]

    def test_clear_all_data(self, test_config, mock_weaviate):
        """Test clearing deletes and recreates both collections"""
        vector_store = make_vector_store(test_config)

        vector_store.clear_all_data()

        mock_weaviate.client.collections.delete.assert_has_calls(
            [call(CATALOG_COLLECTION), call(CONTENT_COLLECTION)]
        )
        assert vector_store.filing_catalog is mock_weaviate.catalog
        assert vector_store.filing_content is mock_weaviate.content

    def test_close(self, test_config, mock_weaviate):
        """Test closing the Weaviate connection"""
        vector_store = make_vector_store(test_config)

        vector_store.close()

        mock_weaviate.client.close.assert_called_once()

    def test_search_results_from_weaviate(self):
        """Test SearchResults.from_weaviate method"""
        response = make_weaviate_response(
            [{"raw_text": "doc1", "ticker": "GOOGL"}, {"raw_text": "doc2", "ticker": "MSFT"}],
            scores=[0.9, 0.4],
        )

        results = SearchResults.from_weaviate(response)

        assert results.documents == ["doc1", "doc2"]
        assert results.metadata == [
            {"raw_text": "doc1", "ticker": "GOOGL"},
            {"raw_text": "doc2", "ticker": "MSFT"},
        ]
        assert results.distances == [0.9, 0.4]
        assert results.error is None
        assert not results.is_empty()

    def test_search_results_from_weaviate_empty(self):
        """Test SearchResults.from_weaviate with no objects"""
        results = SearchResults.from_weaviate(make_weaviate_response([]))

        assert results.is_empty()
        assert results.error is None

    def test_search_results_empty(self):
        """Test SearchResults.empty method"""
        results = SearchResults.empty("Test error message")

        assert results.documents == []
        assert results.metadata == []
        assert results.distances == []
        assert results.error == "Test error message"
        assert results.is_empty()


class TestRerank:
    """Cross-encoder reranking of the hybrid search candidates"""

    @pytest.fixture
    def cross_encoder(self):
        with patch("vector_store.CrossEncoder") as mock_ce_class:
            yield mock_ce_class

    def make_reranking_store(self, cfg, candidates=3):
        return VectorStore(
            host=cfg.WEAVIATE_HOST,
            port=cfg.WEAVIATE_PORT,
            grpc_port=cfg.WEAVIATE_GRPC_PORT,
            embedding_model=cfg.EMBEDDING_MODEL,
            max_results=2,
            alpha=cfg.HYBRID_ALPHA,
            query_prefix=QUERY_PREFIX,
            rerank_model="BAAI/bge-reranker-base",
            rerank_candidates=candidates,
        )

    def test_no_reranker_loaded_by_default(self, test_config, mock_weaviate, cross_encoder):
        """Without rerank_model, no cross-encoder is loaded and hybrid gets limit = max_results"""
        vector_store = make_vector_store(test_config)
        vector_store.search("Google Cloud revenue")

        cross_encoder.assert_not_called()
        assert hybrid_kwargs(mock_weaviate.content)["limit"] == 5

    def test_reranker_loads_cross_encoder_model(self, test_config, mock_weaviate, cross_encoder):
        """The cross-encoder model named by rerank_model is loaded once at start-up"""
        self.make_reranking_store(test_config)

        cross_encoder.assert_called_once_with("BAAI/bge-reranker-base")

    def test_rerank_fetches_candidates_and_returns_top_by_cross_encoder(
        self, test_config, mock_weaviate, cross_encoder
    ):
        """Hybrid search fetches rerank_candidates; the cross-encoder order decides the top max_results"""
        mock_weaviate.content.query.hybrid.return_value = make_weaviate_response(
            [content_props("first"), content_props("second"), content_props("third")]
        )
        # Cross-encoder ranks the hybrid #3 highest, then #1, then #2
        cross_encoder.return_value.predict.return_value = [0.2, 0.1, 0.9]
        vector_store = self.make_reranking_store(test_config, candidates=3)

        result = vector_store.search("Google Cloud revenue")

        assert hybrid_kwargs(mock_weaviate.content)["limit"] == 3
        assert result.documents == ["third", "first"]
        assert result.distances == pytest.approx([0.9, 0.2])

    def test_rerank_scores_query_against_chunk_content(
        self, test_config, mock_weaviate, cross_encoder
    ):
        """The cross-encoder reads (query, content) pairs: content keeps the company / Item context"""
        props = content_props("Google Cloud revenues increased")
        mock_weaviate.content.query.hybrid.return_value = make_weaviate_response([props])
        cross_encoder.return_value.predict.return_value = [0.5]
        vector_store = self.make_reranking_store(test_config)

        vector_store.search("Google Cloud revenue")

        pairs = cross_encoder.return_value.predict.call_args.args[0]
        assert pairs == [("Google Cloud revenue", props["content"])]

    def test_rerank_candidates_never_below_limit(self, test_config, mock_weaviate, cross_encoder):
        """Asking for more results than rerank_candidates still fetches enough candidates"""
        vector_store = self.make_reranking_store(test_config, candidates=3)

        vector_store.search("Google Cloud revenue", limit=8)

        assert hybrid_kwargs(mock_weaviate.content)["limit"] == 8

    def test_rerank_skipped_when_no_candidates(self, test_config, mock_weaviate, cross_encoder):
        """No hybrid results: the cross-encoder is not called and the result is empty"""
        vector_store = self.make_reranking_store(test_config)

        result = vector_store.search("Google Cloud revenue")

        cross_encoder.return_value.predict.assert_not_called()
        assert result.is_empty()


class TestIsPlaceholderCompany:
    @pytest.mark.parametrize("name", ["any", "All", " all companies ", "every company", "companies", "general",
                                      "various", "multiple", "unknown", "N/A", "na", "null", "none", "", "   "])
    def test_placeholders(self, name):
        assert is_placeholder_company(name)

    @pytest.mark.parametrize("name", ["Apple", "MSFT", "Visa", "V", "Costco", "Alphabet Inc."])
    def test_real_companies(self, name):
        assert not is_placeholder_company(name)

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import weaviate
from models import Filing, FilingChunk
from sentence_transformers import CrossEncoder, SentenceTransformer
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.query import Filter, MetadataQuery
from weaviate.util import generate_uuid5

logger = logging.getLogger(__name__)

CATALOG_COLLECTION = "FilingCatalog"  # One object per filing (for name resolution)
CONTENT_COLLECTION = "FilingContent"  # One object per chunk (for search)


@dataclass
class SearchResults:
    """Container for search results with metadata"""

    documents: List[str]
    metadata: List[Dict[str, Any]]
    distances: List[float]  # Hybrid search scores (higher is better)
    error: Optional[str] = None

    @classmethod
    def from_weaviate(cls, response) -> "SearchResults":
        """Create SearchResults from a Weaviate query response"""
        documents, metadata, distances = [], [], []
        for obj in response.objects:
            properties = dict(obj.properties)
            documents.append(properties.get("raw_text", ""))
            metadata.append(properties)
            distances.append(obj.metadata.score if obj.metadata else None)
        return cls(documents=documents, metadata=metadata, distances=distances)

    @classmethod
    def empty(cls, error_msg: str) -> "SearchResults":
        """Create empty results with error message"""
        return cls(documents=[], metadata=[], distances=[], error=error_msg)

    def is_empty(self) -> bool:
        """Check if results are empty"""
        return len(self.documents) == 0


GENERIC_WORDS = {"inc", "corp", "corporation", "company", "the", "group", "holdings", "and", "co"}

# What a model puts in company_name when the question is not about one company
# ('What is free cash flow?' -> company_name='any'): search every filing instead
PLACEHOLDER_COMPANIES = {"any", "all", "none", "n/a", "na", "null", "general", "various", "multiple",
                         "unknown", "any company", "all companies", "every company", "companies"}


def is_placeholder_company(company_name: str) -> bool:
    """True for an empty or placeholder company name (see PLACEHOLDER_COMPANIES)"""
    return company_name.strip().lower() in PLACEHOLDER_COMPANIES | {""}


def not_found_message(company_name: str) -> str:
    return f"No company found matching '{company_name}'. It is not in the knowledge base."


def _names_match(company_name: str, ticker: str, resolved_company: str) -> bool:
    """The catalog's hybrid search always returns the closest company, even for one not
    in the knowledge base ('Baidu' -> Microsoft, 'Netflix' -> Coca-Cola). Accept it only
    if a word of the name appears in the resolved company's name, or starts with its
    ticker of 4+ letters ('google' for GOOGL)."""
    if company_name.strip().upper() == ticker:
        return True
    resolved = resolved_company.lower()
    words = [w for w in re.findall(r"[a-z]+", company_name.lower()) if len(w) >= 3 and w not in GENERIC_WORDS]
    long_ticker = ticker.lower() if len(ticker) >= 4 else None
    return any(w in resolved or (long_ticker and w.startswith(long_ticker)) for w in words)


class VectorStore:
    """Vector storage using Weaviate (hybrid vector + BM25 search) for filings"""

    def __init__(
        self,
        host: str,
        port: int,
        grpc_port: int,
        embedding_model: str,
        max_results: int = 5,
        alpha: float = 0.5,
        query_prefix: str = "",
        rerank_model: Optional[str] = None,
        rerank_candidates: int = 30,
    ):
        self.max_results = max_results
        self.alpha = alpha
        self.query_prefix = query_prefix
        self.rerank_candidates = rerank_candidates

        # Optional cross-encoder: hybrid search fetches rerank_candidates chunks,
        # the cross-encoder reads each (query, chunk) pair and keeps the best ones
        self.reranker = CrossEncoder(rerank_model) if rerank_model else None

        # Initialize Weaviate client
        self.client = weaviate.connect_to_local(
            host=host, port=port, grpc_port=grpc_port
        )

        # Set up sentence transformer embedding model (vectors are computed here,
        # not inside Weaviate, so the same model embeds passages and queries)
        self.embedding_model = SentenceTransformer(embedding_model)

        # Create collections for different types of data
        self.filing_catalog = self._create_collection(
            CATALOG_COLLECTION, self._catalog_properties()
        )  # Filing titles / companies
        self.filing_content = self._create_collection(
            CONTENT_COLLECTION, self._content_properties()
        )  # Actual filing text

    @staticmethod
    def _catalog_properties() -> List[Property]:
        return [
            Property(name="filing_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="title", data_type=DataType.TEXT),
            Property(name="ticker", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="company", data_type=DataType.TEXT),
            Property(name="form", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="period_of_report", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="filing_date", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="sector", data_type=DataType.TEXT),
            Property(name="filing_link", data_type=DataType.TEXT, skip_vectorization=True, index_searchable=False),
            Property(name="sections_json", data_type=DataType.TEXT, index_searchable=False),
            Property(name="section_count", data_type=DataType.INT),
        ]

    @staticmethod
    def _content_properties() -> List[Property]:
        return [
            Property(name="content", data_type=DataType.TEXT),  # BM25 searches this
            Property(name="raw_text", data_type=DataType.TEXT, index_searchable=False),
            Property(name="filing_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="ticker", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="company", data_type=DataType.TEXT, index_searchable=False),
            Property(name="form", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="period_of_report", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="item_number", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="section_title", data_type=DataType.TEXT, index_searchable=False),
            Property(name="filing_link", data_type=DataType.TEXT, index_searchable=False),
            Property(name="is_table", data_type=DataType.BOOL),
            Property(name="chunk_index", data_type=DataType.INT),
        ]

    def _create_collection(self, name: str, properties: List[Property]):
        """Create or get a Weaviate collection (vectors are supplied by us)"""
        if not self.client.collections.exists(name):
            self.client.collections.create(
                name=name,
                properties=properties,
                vector_config=Configure.Vectors.self_provided(),
            )
        return self.client.collections.get(name)

    def _embed(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        """Embed passages with the sentence transformer (normalized for cosine)"""
        vectors = self.embedding_model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return [v.tolist() for v in vectors]

    def _embed_query(self, query: str) -> List[float]:
        """Embed a search query (BGE models expect an instruction prefix)"""
        return self._embed([self.query_prefix + query])[0]

    def search(
        self,
        query: str,
        company_name: Optional[str] = None,
        form_type: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> SearchResults:
        """
        Main search interface that handles company resolution and content search.

        Args:
            query: What to search for in filing content
            company_name: Optional company name or ticker to filter by
            form_type: Optional filing type to filter by ("10-K" or "10-Q")
            limit: Maximum results to return

        Returns:
            SearchResults object with documents and metadata
        """
        # Step 1: Resolve company name if provided
        ticker = None
        if company_name and not is_placeholder_company(company_name):
            ticker = self._resolve_company_name(company_name)
            if not ticker:
                return SearchResults.empty(not_found_message(company_name))

        # Step 2: Build filter for content search
        filters = self._build_filter(ticker, form_type)

        # Step 3: Hybrid search (BM25 keyword + vector) over filing content
        # Use provided limit or fall back to configured max_results
        search_limit = limit if limit is not None else self.max_results
        # With a reranker, fetch more candidates than needed and let it pick
        fetch_limit = max(search_limit, self.rerank_candidates) if self.reranker else search_limit

        try:
            response = self.filing_content.query.hybrid(
                query=query,
                vector=self._embed_query(query),
                alpha=self.alpha,
                query_properties=["content"],
                limit=fetch_limit,
                filters=filters,
                return_metadata=MetadataQuery(score=True),
            )
            results = SearchResults.from_weaviate(response)
            if self.reranker and not results.is_empty():
                results = self._rerank(query, results, search_limit)
        except Exception as e:
            logger.debug("Search error for %r: %s", query, e)
            return SearchResults.empty(f"Search error: {str(e)}")

        logger.debug(
            "Search %r company=%r->%s form=%s alpha=%s limit=%d: %d result(s)",
            query, company_name, ticker, form_type, self.alpha, search_limit, len(results.documents),
        )
        for rank, (meta, score) in enumerate(zip(results.metadata, results.distances), 1):
            score_text = f"{score:.3f}" if score is not None else "n/a"
            logger.debug(
                "  #%d score=%s %s %s (%s) Item %s%s: %.80r",
                rank, score_text, meta.get("ticker"), meta.get("form"), meta.get("period_of_report"),
                meta.get("item_number"), " (table)" if meta.get("is_table") else "",
                meta.get("raw_text", ""),
            )
        return results

    def _rerank(self, query: str, results: SearchResults, limit: int) -> SearchResults:
        """Re-order hybrid candidates by cross-encoder score and keep the top `limit`.

        The cross-encoder reads `content` (passage with its company / Item context),
        so e.g. a bare table of numbers still shows which statement it belongs to.
        Returned scores are the cross-encoder's (higher is better).
        """
        pairs = [(query, meta.get("content", "")) for meta in results.metadata]
        scores = [float(s) for s in self.reranker.predict(pairs)]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
        return SearchResults(
            documents=[results.documents[i] for i in order],
            metadata=[results.metadata[i] for i in order],
            distances=[scores[i] for i in order],
        )

    def _resolve_company_name(self, company_name: str) -> Optional[str]:
        """Find the ticker for a company name ('Alphabet', 'GOOGL', 'Microsoft')"""
        try:
            # Exact ticker match first
            response = self.filing_catalog.query.fetch_objects(
                filters=Filter.by_property("ticker").equal(company_name.strip().upper()),
                limit=1,
            )
            if response.objects:
                return response.objects[0].properties["ticker"]

            # Otherwise use hybrid search over the catalog
            response = self.filing_catalog.query.hybrid(
                query=company_name,
                vector=self._embed_query(company_name),
                alpha=self.alpha,
                limit=1,
            )
            if response.objects:
                props = response.objects[0].properties
                if _names_match(company_name, props["ticker"], props.get("company") or ""):
                    return props["ticker"]
        except Exception as e:
            print(f"Error resolving company name: {e}")

        return None

    def _build_filter(self, ticker: Optional[str], form_type: Optional[str]):
        """Build Weaviate filter from search parameters"""
        conditions = []
        if ticker:
            conditions.append(Filter.by_property("ticker").equal(ticker))
        if form_type:
            conditions.append(Filter.by_property("form").equal(form_type.strip().upper()))

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return Filter.all_of(conditions)

    def add_filing_metadata(self, filing: Filing):
        """Add filing information to the catalog for name resolution"""
        sections_metadata = [
            {"item_number": s.item_number, "title": s.title} for s in filing.sections
        ]
        catalog_text = f"{filing.company} {filing.ticker} {filing.sector or ''} {filing.title}"

        self.filing_catalog.data.insert(
            properties={
                "filing_id": filing.filing_id,
                "title": filing.title,
                "ticker": filing.ticker,
                "company": filing.company,
                "form": filing.form,
                "period_of_report": filing.period_of_report,
                "filing_date": filing.filing_date,
                "sector": filing.sector,
                "filing_link": filing.filing_link,
                "sections_json": json.dumps(sections_metadata),  # Serialize as JSON string
                "section_count": len(filing.sections),
            },
            vector=self._embed([catalog_text])[0],
            uuid=generate_uuid5(filing.filing_id),
        )

    def add_filing_content(self, chunks: List[FilingChunk]):
        """Add filing content chunks to the vector store"""
        if not chunks:
            return

        vectors = self._embed([chunk.content for chunk in chunks], show_progress=True)

        with self.filing_content.batch.fixed_size(batch_size=200) as batch:
            for chunk, vector in zip(chunks, vectors):
                batch.add_object(
                    properties={
                        "content": chunk.content,
                        "raw_text": chunk.raw_text,
                        "filing_id": chunk.filing_id,
                        "ticker": chunk.ticker,
                        "company": chunk.company,
                        "form": chunk.form,
                        "period_of_report": chunk.period_of_report,
                        "item_number": chunk.item_number,
                        "section_title": chunk.section_title,
                        "filing_link": chunk.filing_link,
                        "is_table": chunk.is_table,
                        "chunk_index": chunk.chunk_index,
                    },
                    vector=vector,
                    # Use filing ID with chunk index for unique, repeatable IDs
                    uuid=generate_uuid5(f"{chunk.filing_id}_{chunk.chunk_index}"),
                )

        failed = self.filing_content.batch.failed_objects
        if failed:
            print(f"Failed to insert {len(failed)} chunks, e.g. {failed[0].message}")

    def clear_all_data(self):
        """Clear all data from both collections"""
        try:
            self.client.collections.delete(CATALOG_COLLECTION)
            self.client.collections.delete(CONTENT_COLLECTION)
            # Recreate collections
            self.filing_catalog = self._create_collection(
                CATALOG_COLLECTION, self._catalog_properties()
            )
            self.filing_content = self._create_collection(
                CONTENT_COLLECTION, self._content_properties()
            )
        except Exception as e:
            print(f"Error clearing data: {e}")

    def get_existing_filing_ids(self) -> List[str]:
        """Get all existing filing IDs from the vector store"""
        try:
            return [
                obj.properties["filing_id"]
                for obj in self.filing_catalog.iterator(return_properties=["filing_id"])
            ]
        except Exception as e:
            print(f"Error getting existing filing IDs: {e}")
            return []

    def get_filing_count(self) -> int:
        """Get the total number of filings in the vector store"""
        try:
            return self.filing_catalog.aggregate.over_all(total_count=True).total_count
        except Exception as e:
            print(f"Error getting filing count: {e}")
            return 0

    def get_chunk_count(self) -> int:
        """Get the total number of chunks in the vector store"""
        try:
            return self.filing_content.aggregate.over_all(total_count=True).total_count
        except Exception as e:
            print(f"Error getting chunk count: {e}")
            return 0

    def get_all_filings_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all filings in the vector store"""
        try:
            parsed_metadata = []
            for obj in self.filing_catalog.iterator():
                filing_meta = dict(obj.properties)
                if "sections_json" in filing_meta:
                    filing_meta["sections"] = json.loads(filing_meta["sections_json"])
                    del filing_meta["sections_json"]  # Remove the JSON string version
                parsed_metadata.append(filing_meta)
            return sorted(parsed_metadata, key=lambda m: (m["ticker"], m["form"]))
        except Exception as e:
            print(f"Error getting filings metadata: {e}")
            return []

    def get_filing_link(self, filing_id: str) -> Optional[str]:
        """Get the sec.gov link for a given filing ID"""
        try:
            obj = self.filing_catalog.query.fetch_object_by_id(generate_uuid5(filing_id))
            return obj.properties.get("filing_link") if obj else None
        except Exception as e:
            print(f"Error getting filing link: {e}")
            return None

    def close(self):
        """Close the Weaviate connection"""
        self.client.close()

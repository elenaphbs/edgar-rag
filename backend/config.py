import logging
import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class Config:
    """Configuration settings for the RAG system"""

    # Anthropic API settings
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    # Which LLM answers: "local" (a self-hosted model, e.g. Qwen, behind an OpenAI-compatible
    # server such as vLLM or Ollama) or "anthropic" (Claude API, the evaluation's reference)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "local")
    LOCAL_LLM_BASE_URL: str = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
    LOCAL_LLM_MODEL: str = os.getenv("LOCAL_LLM_MODEL", "qwen3:8b")
    # Optional: "none" turns off the local model's thinking (faster); unset = model default
    LOCAL_LLM_REASONING_EFFORT: Optional[str] = os.getenv("LOCAL_LLM_REASONING_EFFORT") or None

    # Embedding model settings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    # BGE models expect this instruction in front of search queries (not passages)
    EMBEDDING_QUERY_PREFIX: str = os.getenv(
        "EMBEDDING_QUERY_PREFIX",
        "Represent this sentence for searching relevant passages: ",
    )

    # Document processing settings
    CHUNK_SIZE: int = 1500  # Size of text chunks for vector storage
    CHUNK_OVERLAP: int = 200  # Characters to overlap between chunks
    MAX_RESULTS: int = int(os.getenv("MAX_RESULTS", "5"))  # Search results per tool call
    MAX_HISTORY: int = 20  # Number of question-answer exchanges to remember

    # Hybrid search: 0 = pure keyword (BM25), 1 = pure vector
    HYBRID_ALPHA: float = float(os.getenv("HYBRID_ALPHA", "0.5"))

    # Cross-encoder reranking: hybrid search fetches RERANK_CANDIDATES chunks, the
    # cross-encoder keeps the best MAX_RESULTS. Off by default (""): it raises the
    # answer-in-top-5 rate (13/23 -> 19/23, evals/RESULTS.md) but adds ~1 s per
    # search and gave Qwen no clear end-to-end gain. Turn on: RERANK_MODEL=BAAI/bge-reranker-base
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "")
    RERANK_CANDIDATES: int = int(os.getenv("RERANK_CANDIDATES", "30"))

    # Weaviate connection
    WEAVIATE_HOST: str = os.getenv("WEAVIATE_HOST", "localhost")
    WEAVIATE_PORT: int = int(os.getenv("WEAVIATE_PORT", "8080"))
    WEAVIATE_GRPC_PORT: int = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))

    # DEBUG logs every query, tool call and ranked search result (see setup_logging)
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Filings location (Markdown + metadata JSON per filing)
    DATA_PATH: str = os.getenv("DATA_PATH", "../data/sec_filings")

    # Standard financial figures from XBRL (scripts/build_facts.py). If the file exists,
    # the LLM gets the get_financial_metric tool; "" or a missing file turns it off.
    FINANCIAL_FACTS_PATH: str = os.getenv("FINANCIAL_FACTS_PATH", "../data/financial_facts.json")

    # After answering, one more LLM call checks the answer against its sources: an answer
    # the sources do not support is replaced by "can't answer", and only the sources it
    # uses are kept, each linked to its supporting quote. "false" turns it off.
    VERIFY_ANSWERS: bool = os.getenv("VERIFY_ANSWERS", "true").lower() != "false"


    @property
    def llm_model_name(self) -> str:
        """Name of the model that answers queries"""
        if self.LLM_PROVIDER != "local":
            return self.ANTHROPIC_MODEL
        if self.LOCAL_LLM_REASONING_EFFORT:
            return f"{self.LOCAL_LLM_MODEL} (reasoning {self.LOCAL_LLM_REASONING_EFFORT})"
        return self.LOCAL_LLM_MODEL


# Our modules; third-party libraries (httpx, weaviate) stay at WARNING
APP_LOGGERS = ("rag_system", "search_tools", "vector_store", "ai_generator")


def setup_logging(level: str = "INFO"):
    """Log to stderr; `level` applies to the app's own modules only"""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for name in APP_LOGGERS:
        logging.getLogger(name).setLevel(level.upper())


config = Config()

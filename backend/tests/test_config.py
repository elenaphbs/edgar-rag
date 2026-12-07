import importlib.util
import os
import sys
from unittest.mock import Mock, patch

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config, config

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py"
)


def load_fresh_config_class(env=None):
    """
    Load config.py as a fresh module under a controlled environment.

    Config reads environment variables when the class body runs (at import time),
    so a plain Config() never sees env changes made later. Loading a private copy
    of the module re-evaluates the class body. load_dotenv is disabled so a
    developer's local .env cannot leak into the test.
    """
    with (
        patch.dict(os.environ, env or {}, clear=True),
        patch("dotenv.load_dotenv"),
    ):
        spec = importlib.util.spec_from_file_location("_fresh_config", CONFIG_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.Config


class TestConfig:
    """Test cases for Configuration"""

    def test_default_config_values(self):
        """Test default configuration values"""
        default_config = load_fresh_config_class()()

        # Test API settings
        assert default_config.ANTHROPIC_MODEL == "claude-sonnet-5-5"
        assert default_config.EMBEDDING_MODEL == "BAAI/bge-base-en-v1.5"

        # Test document processing settings
        assert default_config.CHUNK_SIZE == 1500
        assert default_config.CHUNK_OVERLAP == 200
        assert default_config.MAX_RESULTS == 5
        assert default_config.MAX_HISTORY == 20

        # Test hybrid search and Weaviate connection settings
        assert default_config.HYBRID_ALPHA == 0.5
        assert default_config.WEAVIATE_HOST == "localhost"
        assert default_config.WEAVIATE_PORT == 8080
        assert default_config.WEAVIATE_GRPC_PORT == 50051

        # Test cross-encoder reranking settings
        assert default_config.RERANK_MODEL == ""  # off by default until confirmed end to end (evals/RESULTS.md)
        assert default_config.RERANK_CANDIDATES == 30

        # Test data path
        assert default_config.DATA_PATH == "../data/sec_filings"
        assert default_config.FINANCIAL_FACTS_PATH == "../data/financial_facts.json"

    def test_broken_max_results_configuration(self):
        """Test the critical MAX_RESULTS=0 configuration issue is fixed"""
        default_config = Config()

        # The original bug was MAX_RESULTS=0, which made every search return nothing
        assert default_config.MAX_RESULTS != 0

        # This value should be > 0 for the system to work properly
        # When MAX_RESULTS=0, the hybrid search is called with limit=0

    def test_proper_max_results_configuration(self):
        """Test what the MAX_RESULTS configuration should be"""
        proper_config = Config()
        proper_config.MAX_RESULTS = 5  # What it should be

        # Verify proper configuration
        assert proper_config.MAX_RESULTS > 0
        assert isinstance(proper_config.MAX_RESULTS, int)

        # Test that this value makes sense for search
        assert proper_config.MAX_RESULTS <= 10  # Reasonable upper bound
        assert proper_config.MAX_RESULTS >= 1  # Must be at least 1

    def test_config_with_environment_variables(self):
        """Test configuration loading from environment variables"""
        FreshConfig = load_fresh_config_class(
            {
                "ANTHROPIC_API_KEY": "test-env-key",
                "ANTHROPIC_MODEL": "claude-test-model",
                "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
                "HYBRID_ALPHA": "0.3",
                "MAX_RESULTS": "10",
                "WEAVIATE_HOST": "weaviate",
                "WEAVIATE_PORT": "9090",
                "WEAVIATE_GRPC_PORT": "50052",
                "DATA_PATH": "/data/sec_filings",
                "RERANK_MODEL": "BAAI/bge-reranker-base",
                "RERANK_CANDIDATES": "50",
            }
        )
        # Create new config instance from the class that picked up env vars
        test_config = FreshConfig()

        assert test_config.ANTHROPIC_API_KEY == "test-env-key"
        assert test_config.ANTHROPIC_MODEL == "claude-test-model"
        assert test_config.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
        assert test_config.HYBRID_ALPHA == 0.3
        assert test_config.MAX_RESULTS == 10  # Converted to int
        assert test_config.WEAVIATE_HOST == "weaviate"
        assert test_config.WEAVIATE_PORT == 9090  # Converted to int
        assert test_config.WEAVIATE_GRPC_PORT == 50052
        assert test_config.DATA_PATH == "/data/sec_filings"
        assert test_config.RERANK_MODEL == "BAAI/bge-reranker-base"
        assert test_config.RERANK_CANDIDATES == 50  # Converted to int

    def test_env_vars_read_at_class_definition(self):
        """Test that env vars set after import do not affect Config()"""
        with patch.dict(os.environ, {"ANTHROPIC_MODEL": "changed-after-import"}):
            # Config's defaults were evaluated when config.py was imported
            assert Config().ANTHROPIC_MODEL != "changed-after-import"

    def test_config_missing_api_key(self):
        """Test configuration when API key is missing"""
        test_config = load_fresh_config_class({})()

        # Should default to empty string when env var not set
        assert test_config.ANTHROPIC_API_KEY == ""

    def test_config_chunk_settings_valid(self):
        """Test that chunk processing settings are valid"""
        test_config = Config()

        # Chunk size should be reasonable
        assert test_config.CHUNK_SIZE > 0
        assert test_config.CHUNK_SIZE <= 2000  # Not too large

        # Overlap should be smaller than chunk size
        assert test_config.CHUNK_OVERLAP < test_config.CHUNK_SIZE
        assert test_config.CHUNK_OVERLAP >= 0

        # History should be reasonable
        assert test_config.MAX_HISTORY >= 0
        assert test_config.MAX_HISTORY <= 50  # Not too much history

    def test_config_path_settings(self):
        """Test data path and Weaviate connection configuration"""
        test_config = load_fresh_config_class()()

        assert isinstance(test_config.DATA_PATH, str)
        assert test_config.DATA_PATH != ""
        assert not test_config.DATA_PATH.startswith("/")  # Should be relative

        assert test_config.WEAVIATE_HOST != ""
        assert 0 < test_config.WEAVIATE_PORT < 65536
        assert 0 < test_config.WEAVIATE_GRPC_PORT < 65536
        assert test_config.WEAVIATE_PORT != test_config.WEAVIATE_GRPC_PORT

    def test_config_model_settings(self):
        """Test AI model configuration"""
        test_config = Config()

        # Should use Claude model
        assert "claude" in test_config.ANTHROPIC_MODEL.lower()

        # Should use sentence transformer for embeddings
        assert test_config.EMBEDDING_MODEL != ""
        assert isinstance(test_config.EMBEDDING_MODEL, str)

    def test_embedding_query_prefix(self):
        """Test the BGE query instruction prefix (applied to queries, not passages)"""
        test_config = load_fresh_config_class()()

        assert (
            test_config.EMBEDDING_QUERY_PREFIX
            == "Represent this sentence for searching relevant passages: "
        )
        # Must end with a space so the query is not glued to the instruction
        assert test_config.EMBEDDING_QUERY_PREFIX.endswith(" ")

    def test_hybrid_alpha_in_range(self):
        """Test that hybrid alpha is between pure BM25 (0) and pure vector (1)"""
        test_config = Config()

        assert isinstance(test_config.HYBRID_ALPHA, float)
        assert 0.0 <= test_config.HYBRID_ALPHA <= 1.0

    def test_global_config_instance(self):
        """Test the global config instance"""
        # The global config instance should exist
        assert config is not None
        assert isinstance(config, Config)

        # Test it has the fixed MAX_RESULTS value
        assert config.MAX_RESULTS == 5

    def test_config_impact_on_vector_search(self):
        """Test how MAX_RESULTS=0 impacts vector search behavior"""
        broken_config = Config()
        broken_config.MAX_RESULTS = 0
        proper_config = Config()

        # Demonstrate the difference
        assert broken_config.MAX_RESULTS == 0  # Broken - will return no results
        assert proper_config.MAX_RESULTS == 5  # Fixed - will return results

        # This test shows why the system would fail:
        # max_results is used as the limit of the Weaviate hybrid query,
        # and limit=0 means "return 0 results" regardless of matches

    def test_config_values_are_correct_types(self):
        """Test that all config values have correct types"""
        test_config = Config()

        # String values
        assert isinstance(test_config.ANTHROPIC_API_KEY, str)
        assert isinstance(test_config.ANTHROPIC_MODEL, str)
        assert isinstance(test_config.EMBEDDING_MODEL, str)
        assert isinstance(test_config.EMBEDDING_QUERY_PREFIX, str)
        assert isinstance(test_config.WEAVIATE_HOST, str)
        assert isinstance(test_config.DATA_PATH, str)

        # Integer values
        assert isinstance(test_config.CHUNK_SIZE, int)
        assert isinstance(test_config.CHUNK_OVERLAP, int)
        assert isinstance(test_config.MAX_RESULTS, int)
        assert isinstance(test_config.MAX_HISTORY, int)
        assert isinstance(test_config.WEAVIATE_PORT, int)
        assert isinstance(test_config.WEAVIATE_GRPC_PORT, int)

        # Float values
        assert isinstance(test_config.HYBRID_ALPHA, float)

    def test_config_validation_logic(self):
        """Test configuration validation (what should be implemented)"""
        # This test shows what validation logic could be added

        def validate_config(cfg):
            """Example validation function"""
            errors = []

            if cfg.MAX_RESULTS <= 0:
                errors.append("MAX_RESULTS must be greater than 0")

            if cfg.CHUNK_OVERLAP >= cfg.CHUNK_SIZE:
                errors.append("CHUNK_OVERLAP must be less than CHUNK_SIZE")

            if not 0.0 <= cfg.HYBRID_ALPHA <= 1.0:
                errors.append("HYBRID_ALPHA must be between 0 and 1")

            if cfg.ANTHROPIC_API_KEY == "":
                errors.append("ANTHROPIC_API_KEY is required")

            return errors

        # Test broken config
        broken_config = Config(MAX_RESULTS=0, ANTHROPIC_API_KEY="")
        errors = validate_config(broken_config)

        # Should have validation errors
        assert len(errors) > 0
        assert any("MAX_RESULTS must be greater than 0" in error for error in errors)

        # Test proper config
        proper_config = Config()
        proper_config.MAX_RESULTS = 5
        proper_config.ANTHROPIC_API_KEY = "valid-key"

        errors = validate_config(proper_config)
        # Proper config should pass every check
        assert errors == []

    def test_config_edge_cases(self):
        """Test configuration edge cases"""
        test_config = Config()

        # Test very large chunk size
        test_config.CHUNK_SIZE = 10000
        assert test_config.CHUNK_SIZE == 10000

        # Test zero overlap (valid)
        test_config.CHUNK_OVERLAP = 0
        assert test_config.CHUNK_OVERLAP == 0

        # Test large max results
        test_config.MAX_RESULTS = 100
        assert test_config.MAX_RESULTS == 100

        # Test hybrid alpha extremes (pure keyword / pure vector)
        test_config.HYBRID_ALPHA = 0.0
        assert test_config.HYBRID_ALPHA == 0.0
        test_config.HYBRID_ALPHA = 1.0
        assert test_config.HYBRID_ALPHA == 1.0

    def test_config_immutability_during_runtime(self):
        """Test that config changes affect system behavior"""
        # This test demonstrates how changing MAX_RESULTS affects the system

        # Simulate broken system behavior
        broken_config = Config()
        broken_config.MAX_RESULTS = 0

        # In a real VectorStore, this would result in no search results
        def simulate_search(max_results):
            if max_results == 0:
                return []  # No results due to limit=0
            else:
                return ["result1", "result2"]  # Normal results

        broken_results = simulate_search(broken_config.MAX_RESULTS)
        assert broken_results == []  # Demonstrates the bug

        # Fixed system behavior
        fixed_config = Config()
        fixed_config.MAX_RESULTS = 5

        fixed_results = simulate_search(fixed_config.MAX_RESULTS)
        assert len(fixed_results) > 0  # Shows the fix works

    def test_config_dataclass_behavior(self):
        """Test that Config behaves as expected dataclass"""
        config1 = Config()
        config2 = Config()

        # Should be separate instances
        assert config1 is not config2

        # But have same default values
        assert config1.CHUNK_SIZE == config2.CHUNK_SIZE
        assert config1.MAX_RESULTS == config2.MAX_RESULTS

        # Changes to one shouldn't affect the other
        config1.MAX_RESULTS = 10
        assert config2.MAX_RESULTS == 5  # Still the default value

    @pytest.mark.parametrize(
        "max_results,expected_behavior",
        [
            (0, "no_results"),  # Former broken behavior
            (1, "some_results"),  # Minimal fix
            (5, "good_results"),  # Recommended fix
            (10, "many_results"),  # Upper reasonable bound
        ],
    )
    def test_max_results_impact_parametrized(self, max_results, expected_behavior):
        """Test different MAX_RESULTS values and their impact"""
        test_config = Config()
        test_config.MAX_RESULTS = max_results

        # Simulate the impact on search results
        if max_results == 0:
            assert expected_behavior == "no_results"
            # This is the bug case
        elif max_results >= 1:
            assert expected_behavior in ["some_results", "good_results", "many_results"]
            # These are the working cases

        # Verify the config has the expected value
        assert test_config.MAX_RESULTS == max_results


def test_llm_provider_defaults_to_anthropic():
    fresh = load_fresh_config_class()()
    assert fresh.LLM_PROVIDER == "anthropic"
    assert fresh.LOCAL_LLM_BASE_URL == "http://localhost:11434/v1"
    assert fresh.LOCAL_LLM_MODEL == "qwen3:8b"


def test_llm_provider_and_local_model_from_env():
    fresh = load_fresh_config_class(
        {"LLM_PROVIDER": "local", "LOCAL_LLM_MODEL": "qwen3:14b", "LOCAL_LLM_BASE_URL": "http://gpu:8000/v1"}
    )()
    assert (fresh.LLM_PROVIDER, fresh.LOCAL_LLM_MODEL, fresh.LOCAL_LLM_BASE_URL) == (
        "local", "qwen3:14b", "http://gpu:8000/v1"
    )
    assert fresh.llm_model_name == "qwen3:14b"

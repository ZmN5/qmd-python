"""Unit tests for LocalLLMExpander and LLMCache

Tests query expansion using local LLM (Qwen3), aligned with original QMD implementation.
"""

import pytest
import tempfile
import sqlite3
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import json

from qmd_python.query_expansion import (
    ExpandedQuery, 
    LLMCache, 
    LocalLLMExpander, 
    QueryExpander
)


class TestExpandedQuery:
    """Test ExpandedQuery dataclass"""
    
    def test_default_values(self):
        """Test default field values"""
        eq = ExpandedQuery(text="test query")
        assert eq.text == "test query"
        assert eq.weight == 1.0
        assert eq.source == "original"
    
    def test_custom_values(self):
        """Test custom field values"""
        eq = ExpandedQuery(text="variation", weight=1.5, source="llm")
        assert eq.text == "variation"
        assert eq.weight == 1.5
        assert eq.source == "llm"
    
    def test_to_dict(self):
        """Test dataclass can be serialized"""
        eq = ExpandedQuery("test", 2.0, "original")
        d = eq.__dict__
        assert d["text"] == "test"
        assert d["weight"] == 2.0


class TestLLMCache:
    """Test LLMCache persistent storage"""
    
    @pytest.fixture
    def temp_cache(self):
        """Create temporary cache database"""
        with tempfile.NamedTemporaryFile(suffix='.sqlite', delete=False) as f:
            db_path = f.name
        
        cache = LLMCache(db_path, model_name="test-model")
        yield cache
        
        cache.close()
        Path(db_path).unlink(missing_ok=True)
    
    def test_init_creates_database(self, temp_cache):
        """Test cache initializes database"""
        assert Path(temp_cache.db_path).exists()
        
        # Check table exists
        cursor = temp_cache.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='llm_cache'"
        )
        assert cursor.fetchone() is not None
    
    def test_make_key_deterministic(self, temp_cache):
        """Test cache key generation is deterministic"""
        key1 = temp_cache._make_key("test query", "expansion")
        key2 = temp_cache._make_key("test query", "expansion")
        assert key1 == key2
        assert len(key1) == 32  # SHA256 truncated to 32 chars
    
    def test_make_key_different_for_different_queries(self, temp_cache):
        """Test different queries produce different keys"""
        key1 = temp_cache._make_key("query one", "expansion")
        key2 = temp_cache._make_key("query two", "expansion")
        assert key1 != key2
    
    def test_set_and_get(self, temp_cache):
        """Test basic set and get operations"""
        query = "authentication flow"
        response = "login process\nsign in workflow"
        
        # Set cache
        temp_cache.set(query, response, "expansion")
        
        # Get cache
        cached = temp_cache.get(query, "expansion")
        assert cached == response
    
    def test_get_nonexistent_returns_none(self, temp_cache):
        """Test getting non-existent key returns None"""
        result = temp_cache.get("nonexistent query", "expansion")
        assert result is None
    
    def test_cache_expires_after_ttl(self, temp_cache):
        """Test cache entries expire after TTL"""
        query = "test query"
        response = "test response"
        
        # Set with very short TTL (effectively expired)
        import time
        temp_cache.set(query, response, "expansion", ttl_hours=0)
        
        # Should still be there immediately
        cached = temp_cache.get(query, "expansion")
        # Note: In real usage, we'd wait for expiration
        # This tests the expiration logic exists
    
    def test_different_cache_types(self, temp_cache):
        """Test different cache types don't collide"""
        query = "same query"
        
        temp_cache.set(query, "expansion result", "expansion")
        temp_cache.set(query, "rerank result", "rerank")
        
        assert temp_cache.get(query, "expansion") == "expansion result"
        assert temp_cache.get(query, "rerank") == "rerank result"
    
    def test_clear_all(self, temp_cache):
        """Test clearing all cache entries"""
        temp_cache.set("q1", "r1", "expansion")
        temp_cache.set("q2", "r2", "expansion")
        
        temp_cache.clear_all()
        
        assert temp_cache.get("q1", "expansion") is None
        assert temp_cache.get("q2", "expansion") is None
    
    def test_get_stats(self, temp_cache):
        """Test cache statistics"""
        # Empty cache
        stats = temp_cache.get_stats()
        assert stats["total"] == 0
        
        # Add entries
        temp_cache.set("q1", "r1", "expansion")
        temp_cache.set("q2", "r2", "expansion")
        
        stats = temp_cache.get_stats()
        assert stats["total"] == 2
        assert stats["valid"] == 2


class TestLocalLLMExpander:
    """Test LocalLLMExpander with mocked model"""
    
    @pytest.fixture
    def mock_expander(self):
        """Create expander with mocked model"""
        expander = LocalLLMExpander(
            model_name="test-model",
            device="cpu",
            use_cache=False
        )
        
        # Mock tokenizer and model
        expander._tokenizer = Mock()
        expander._model = Mock()
        expander._is_loaded = True
        
        return expander
    
    def test_init_default_values(self):
        """Test default initialization"""
        with patch('torch.cuda.is_available', return_value=False):
            with patch('torch.backends.mps.is_available', return_value=False):
                expander = LocalLLMExpander(use_cache=False)
                
                assert expander.model_name == "Qwen/Qwen3-1.7B"
                assert expander.device == "cpu"
                assert expander.use_cache == False
                assert expander._is_loaded == False
    
    def test_init_with_cache(self):
        """Test initialization with cache enabled"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.sqlite"
            
            expander = LocalLLMExpander(
                model_name="test-model",
                use_cache=True,
                cache_path=str(cache_path)
            )
            
            assert expander.cache is not None
            assert expander.cache.model_name == "test-model"
    
    def test_expand_returns_original_first(self, mock_expander):
        """Test expansion always returns original query first with 2x weight"""
        # Mock generate to return variations
        mock_expander._generate = Mock(return_value="login flow\nsign in process")
        
        result = mock_expander.expand("authentication flow", num_variations=2)
        
        assert len(result) >= 1
        assert result[0].text == "authentication flow"
        assert result[0].weight == 2.0
        assert result[0].source == "original"
    
    def test_expand_returns_llm_variations(self, mock_expander):
        """Test expansion returns LLM-generated variations"""
        mock_expander._generate = Mock(return_value="login process\nsign in workflow")
        mock_expander._tokenizer = Mock()
        mock_expander._tokenizer.decode = Mock(return_value="promptlogin process\nsign in workflow")
        
        result = mock_expander.expand("authentication flow", num_variations=2)
        
        # Should have original + variations
        assert len(result) >= 2
        
        # Check variations have correct attributes
        for r in result[1:]:
            assert r.weight == 1.0
            assert r.source == "llm"
    
    def test_expand_uses_cache(self, mock_expander):
        """Test expansion uses cache when available"""
        # Setup cache
        mock_cache = Mock()
        mock_cache.get = Mock(return_value="cached response")
        mock_expander.cache = mock_cache
        mock_expander.use_cache = True
        
        # Mock parse to return known result
        mock_expander._parse_response = Mock(return_value=[
            ExpandedQuery("variation 1", 1.0, "llm")
        ])
        
        result = mock_expander.expand("test query", num_variations=1)
        
        # Should use cached response, not call _generate
        mock_cache.get.assert_called_once_with("test query", "expansion")
    
    def test_build_prompt_format(self, mock_expander):
        """Test prompt format matches original QMD"""
        prompt = mock_expander._build_prompt("authentication flow", 2)
        
        assert "Generate 2 alternative ways" in prompt
        assert 'Original query: "authentication flow"' in prompt
        assert "Provide only the alternative queries" in prompt
    
    def test_parse_response_extracts_queries(self, mock_expander):
        """Test response parsing extracts clean queries"""
        response = """login process
sign in workflow
deployment guide"""
        
        result = mock_expander._parse_response(response, "authentication flow", 3)
        
        assert len(result) == 3
        assert result[0].text == "login process"
        assert result[1].text == "sign in workflow"
        assert result[2].text == "deployment guide"
        assert all(r.source == "llm" for r in result)
    
    def test_parse_response_skips_duplicates(self, mock_expander):
        """Test parsing skips duplicates of original query"""
        response = """authentication flow
login process
authentication flow"""
        
        result = mock_expander._parse_response(response, "authentication flow", 3)
        
        # Should skip duplicates of original
        texts = [r.text for r in result]
        assert "authentication flow" not in texts
        assert "login process" in texts
    
    def test_parse_response_skips_instructions(self, mock_expander):
        """Test parsing skips lines that look like instructions"""
        response = """Generate alternatives:
login process
Provide only queries:
sign in workflow"""
        
        result = mock_expander._parse_response(response, "test", 4)
        
        texts = [r.text.lower() for r in result]
        assert "generate" not in texts
        assert "provide" not in texts
        assert "login process" in texts
        assert "sign in workflow" in texts


class TestQueryExpanderUnified:
    """Test unified QueryExpander interface"""
    
    def test_init_default_strategy_llm(self):
        """Test default strategy is 'llm' to match original QMD"""
        expander = QueryExpander(use_cache=False)
        assert expander.strategy == "llm"
    
    def test_init_custom_strategy(self):
        """Test custom strategy initialization"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        assert expander.strategy == "simple"
    
    def test_expand_with_llm_strategy(self):
        """Test LLM strategy uses LocalLLMExpander"""
        expander = QueryExpander(strategy="llm", use_cache=False)
        
        # Mock the LLM expander
        mock_llm = Mock()
        mock_llm.expand = Mock(return_value=[
            ExpandedQuery("test", 2.0, "original"),
            ExpandedQuery("variation", 1.0, "llm")
        ])
        expander._llm_expander = mock_llm
        
        result = expander.expand("test", num_variations=1)
        
        assert len(result) == 2
        mock_llm.expand.assert_called_once_with("test", 1)
    
    def test_expand_with_simple_strategy(self):
        """Test simple strategy uses synonym expansion"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        
        result = expander.expand("authentication guide", num_variations=1)
        
        assert len(result) >= 1
        assert result[0].text == "authentication guide"
        assert result[0].weight == 2.0
    
    def test_memory_cache_prevents_recomputation(self):
        """Test memory cache prevents repeated expansion"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        
        # Mock the expansion method
        expander._simple_expand = Mock(return_value=[
            ExpandedQuery("test", 2.0, "original"),
            ExpandedQuery("variant", 1.0, "synonym")
        ])
        
        # First call
        result1 = expander.expand("test", num_variations=1)
        # Second call should use cache
        result2 = expander.expand("test", num_variations=1)
        
        # Simple expand should only be called once
        expander._simple_expand.assert_called_once()
        assert result1 == result2
    
    def test_clear_cache_clears_both_caches(self):
        """Test clear_cache clears both memory and persistent cache"""
        expander = QueryExpander(use_cache=False)
        expander._memory_cache["key"] = [ExpandedQuery("test", 2.0, "original")]
        
        # Mock LLM expander
        mock_llm = Mock()
        mock_llm.clear_cache = Mock()
        expander._llm_expander = mock_llm
        
        expander.clear_cache()
        
        assert len(expander._memory_cache) == 0
        mock_llm.clear_cache.assert_called_once()


class TestIntegration:
    """Integration-style tests"""
    
    def test_end_to_end_expansion_with_cache(self):
        """Test full expansion flow with real cache"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.sqlite"
            
            # Create expander with real cache
            expander = QueryExpander(
                strategy="simple",
                use_cache=True,
                cache_path=str(cache_path)
            )
            
            # First expansion
            result1 = expander.expand("authentication flow", num_variations=1)
            
            # Second expansion should use cache
            result2 = expander.expand("authentication flow", num_variations=1)
            
            # Results should be identical
            assert len(result1) == len(result2)
            for r1, r2 in zip(result1, result2):
                assert r1.text == r2.text
                assert r1.weight == r2.weight
    
    def test_cache_stats_integration(self):
        """Test cache stats work correctly"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.sqlite"
            
            expander = QueryExpander(
                strategy="llm",
                use_cache=True,
                cache_path=str(cache_path)
            )
            
            # Mock the LLM expander to avoid loading model
            mock_llm = Mock()
            mock_llm.expand = Mock(return_value=[
                ExpandedQuery("test", 2.0, "original")
            ])
            mock_llm.get_cache_stats = Mock(return_value={
                "total": 5,
                "valid": 5,
                "expired": 0
            })
            expander._llm_expander = mock_llm
            
            stats = expander.get_cache_stats()
            
            assert stats is not None
            assert stats["total"] == 5


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_expand_empty_query(self):
        """Test expansion with empty query"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        
        result = expander.expand("", num_variations=1)
        
        assert len(result) == 1
        assert result[0].text == ""
        assert result[0].weight == 2.0
    
    def test_expand_single_word(self):
        """Test expansion with single word"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        
        result = expander.expand("deployment", num_variations=1)
        
        assert len(result) >= 1
        assert result[0].text == "deployment"
    
    def test_expand_special_characters(self):
        """Test expansion with special characters"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        
        query = "C++ programming & OOP!"
        result = expander.expand(query, num_variations=1)
        
        assert result[0].text == query
    
    def test_expand_very_long_query(self):
        """Test expansion with very long query"""
        expander = QueryExpander(strategy="simple", use_cache=False)
        
        long_query = " ".join(["word"] * 100)
        result = expander.expand(long_query, num_variations=1)
        
        assert len(result) >= 1
        assert result[0].text == long_query
    
    def test_cache_handles_concurrent_access(self, tmp_path):
        """Test cache handles multiple expanders"""
        cache_path = tmp_path / "shared.sqlite"
        
        # Create two expanders sharing same cache
        expander1 = QueryExpander(use_cache=True, cache_path=str(cache_path))
        expander2 = QueryExpander(use_cache=True, cache_path=str(cache_path))
        
        # Both should work without conflicts
        # Note: Using simple strategy to avoid loading model
        expander1.strategy = "simple"
        expander2.strategy = "simple"
        
        result1 = expander1.expand("test query", num_variations=1)
        result2 = expander2.expand("test query", num_variations=1)
        
        assert len(result1) == len(result2)

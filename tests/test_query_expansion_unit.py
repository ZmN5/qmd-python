"""Unit tests for QueryExpander"""

import pytest
from unittest.mock import Mock

from qmd_python.query_expansion import QueryExpander, ExpandedQuery, DummyLLMClient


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
        eq = ExpandedQuery(text="variation", weight=1.5, source="synonym")
        assert eq.text == "variation"
        assert eq.weight == 1.5
        assert eq.source == "synonym"


class TestQueryExpander:
    """Test QueryExpander functionality"""
    
    def test_init_default_strategy(self):
        """Test default strategy initialization"""
        expander = QueryExpander()
        assert expander.strategy == "simple"
        assert expander.llm_client is None
        assert expander._cache == {}
    
    def test_init_custom_strategy(self):
        """Test custom strategy initialization"""
        mock_llm = Mock()
        expander = QueryExpander(strategy="llm", llm_client=mock_llm)
        assert expander.strategy == "llm"
        assert expander.llm_client is mock_llm
    
    def test_expand_returns_original_first(self):
        """Test that expansion always returns original query first"""
        expander = QueryExpander()
        query = "machine learning"
        
        result = expander.expand(query, num_variations=2)
        
        assert len(result) >= 1
        assert result[0].text == query
        assert result[0].source == "original"
        assert result[0].weight == 2.0
    
    def test_expand_caches_results(self):
        """Test that expansion results are cached"""
        expander = QueryExpander()
        query = "test query"
        
        # First expansion
        result1 = expander.expand(query, num_variations=1)
        assert len(expander._cache) == 1
        
        # Second expansion should use cache
        result2 = expander.expand(query, num_variations=1)
        assert result1 == result2  # Same objects due to cache
    
    def test_expand_different_cache_keys(self):
        """Test that different parameters create different cache entries"""
        expander = QueryExpander()
        query = "test query"
        
        expander.expand(query, num_variations=1)
        expander.expand(query, num_variations=2)
        
        assert len(expander._cache) == 2
    
    def test_clear_cache(self):
        """Test cache clearing"""
        expander = QueryExpander()
        expander.expand("test", num_variations=1)
        assert len(expander._cache) == 1
        
        expander.clear_cache()
        assert len(expander._cache) == 0
    
    def test_simple_expand_synonyms(self):
        """Test synonym-based expansion"""
        expander = QueryExpander(strategy="simple")
        query = "authentication flow"
        
        result = expander.expand(query, num_variations=2)
        
        # Should have original + variations
        assert len(result) >= 2
        
        # Check variations are different from original
        variations = result[1:]
        for v in variations:
            assert v.text.lower() != query.lower()
            assert v.weight == 1.0
    
    def test_simple_expand_no_synonyms_match(self):
        """Test expansion when no synonyms match"""
        expander = QueryExpander(strategy="simple")
        query = "xyzabc123nonsense"  # No synonyms should match
        
        result = expander.expand(query, num_variations=2)
        
        # Should still return original
        assert len(result) >= 1
        assert result[0].text == query
    
    def test_simple_expand_zero_variations(self):
        """Test expansion with zero variations requested"""
        expander = QueryExpander(strategy="simple")
        query = "test query"
        
        result = expander.expand(query, num_variations=0)
        
        # Should only return original
        assert len(result) == 1
        assert result[0].source == "original"
    
    def test_llm_expand_without_client(self):
        """Test LLM expansion falls back to simple when no client"""
        expander = QueryExpander(strategy="llm")  # No llm_client
        query = "deployment guide"
        
        result = expander.expand(query, num_variations=1)
        
        # Should fallback to simple expansion
        assert len(result) >= 1
    
    def test_llm_expand_with_mock_client(self):
        """Test LLM expansion with mock client"""
        mock_llm = Mock()
        mock_llm.complete.return_value = "login process\ndeploy tutorial"
        
        expander = QueryExpander(strategy="llm", llm_client=mock_llm)
        query = "authentication flow"
        
        result = expander.expand(query, num_variations=2)
        
        assert len(result) >= 2
        mock_llm.complete.assert_called_once()
        
        # Check LLM was called with appropriate prompt
        call_args = mock_llm.complete.call_args[0][0]
        assert query in call_args
    
    def test_llm_expand_handles_error(self):
        """Test LLM expansion handles errors gracefully"""
        mock_llm = Mock()
        mock_llm.complete.side_effect = Exception("LLM error")
        
        expander = QueryExpander(strategy="llm", llm_client=mock_llm)
        query = "test query"
        
        # Should not raise exception
        result = expander.expand(query, num_variations=1)
        
        # Should fallback to simple expansion
        assert len(result) >= 1


class TestDummyLLMClient:
    """Test DummyLLMClient"""
    
    def test_complete_returns_string(self):
        """Test that complete returns a string"""
        client = DummyLLMClient()
        prompt = "Original query: \"machine learning\""
        
        result = client.complete(prompt)
        
        assert isinstance(result, str)
        assert len(result) > 0
    
    def test_complete_generates_variations(self):
        """Test that complete generates query variations"""
        client = DummyLLMClient()
        prompt = 'Original query: "deployment guide"'
        
        result = client.complete(prompt)
        
        lines = [l for l in result.split('\n') if l.strip()]
        assert len(lines) >= 1


class TestQueryExpansionEdgeCases:
    """Test edge cases"""
    
    def test_empty_query(self):
        """Test expansion with empty query"""
        expander = QueryExpander()
        result = expander.expand("", num_variations=1)
        
        assert len(result) == 1
        assert result[0].text == ""
    
    def test_single_word_query(self):
        """Test expansion with single word"""
        expander = QueryExpander()
        result = expander.expand("deployment", num_variations=2)
        
        assert len(result) >= 1
        assert result[0].text == "deployment"
    
    def test_very_long_query(self):
        """Test expansion with very long query"""
        expander = QueryExpander()
        long_query = " ".join(["word"] * 100)
        
        result = expander.expand(long_query, num_variations=1)
        
        assert len(result) >= 1
    
    def test_special_characters(self):
        """Test expansion with special characters"""
        expander = QueryExpander()
        query = "C++ programming & OOP concepts!"
        
        result = expander.expand(query, num_variations=1)
        
        assert len(result) >= 1
        assert result[0].text == query
    
    def test_unicode_characters(self):
        """Test expansion with unicode characters"""
        expander = QueryExpander()
        query = "机器学习基础"  # Chinese
        
        result = expander.expand(query, num_variations=1)
        
        assert len(result) >= 1
        assert result[0].text == query

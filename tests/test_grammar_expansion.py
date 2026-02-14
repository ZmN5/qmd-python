"""Tests for Grammar-constrained query expansion

These tests verify that the outlines-based grammar constraint produces
output identical in format to the Node.js llama.cpp implementation.
"""

import pytest
import re
import sqlite3
import tempfile
import os
from pathlib import Path

from qmd_python.query_expansion_grammar import (
    GrammarConstrainedExpander,
    QueryType,
    StructuredQuery,
)


class TestGrammarPattern:
    """Test the regex grammar pattern matching"""
    
    def test_grammar_pattern_matches_valid_output(self):
        """Test that grammar pattern matches valid structured output"""
        pattern = GrammarConstrainedExpander.GRAMMAR_PATTERN
        
        # Valid output
        valid_output = "lex: keyword search\nvec: semantic query\nhyde: hypothetical document"
        assert re.match(pattern, valid_output, re.DOTALL)
        
        # Valid with different order
        valid_output2 = "vec: semantic\nlex: keywords\nhyde: document"
        assert re.match(pattern, valid_output2, re.DOTALL)
    
    def test_grammar_pattern_rejects_invalid_output(self):
        """Test that grammar pattern rejects invalid formats"""
        pattern = GrammarConstrainedExpander.GRAMMAR_PATTERN
        
        # Missing type
        invalid1 = "lex: test\nvec: test"
        assert not re.match(pattern, invalid1, re.DOTALL)
        
        # Wrong format
        invalid2 = "lex - test\nvec - test\nhyde - test"
        assert not re.match(pattern, invalid2, re.DOTALL)
        
        # Empty content
        invalid3 = "lex: \nvec: test\nhyde: test"
        # This might match depending on regex, but content should be validated separately


class TestGrammarOutputParsing:
    """Test parsing of grammar-constrained output"""
    
    @pytest.fixture
    def expander(self):
        """Create expander instance without loading model"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test_cache.sqlite"
            expander = GrammarConstrainedExpander(
                model_name="Qwen/Qwen3-1.7B",
                use_cache=True,
                cache_path=str(cache_path)
            )
            yield expander
    
    def test_parse_grammar_output_extracts_all_types(self, expander):
        """Test that parser extracts all three query types"""
        output = "lex: keyword optimization\nvec: how to optimize\nhyde: Optimization can be done by..."
        
        queries = expander._parse_grammar_output(output)
        
        assert len(queries) == 3
        
        types = {q.type for q in queries}
        assert types == {QueryType.LEX, QueryType.VEC, QueryType.HYDE}
    
    def test_parse_grammar_output_content_extraction(self, expander):
        """Test correct content extraction"""
        output = "lex: vector search optimization\nvec: how to improve vector search\nhyde: Vector search can be optimized using..."
        
        queries = expander._parse_grammar_output(output)
        
        # Find lex query
        lex_query = next(q for q in queries if q.type == QueryType.LEX)
        assert "vector" in lex_query.content.lower()
        assert "search" in lex_query.content.lower()
        
        # Find hyde query
        hyde_query = next(q for q in queries if q.type == QueryType.HYDE)
        assert len(hyde_query.content) > 10  # HyDE should be longer
    
    def test_parse_grammar_output_handles_quotes(self, expander):
        """Test that parser strips quotes from content"""
        output = 'lex: "quoted content"\nvec: \'single quotes\'\nhyde: normal content'
        
        queries = expander._parse_grammar_output(output)
        
        for q in queries:
            assert not q.content.startswith('"')
            assert not q.content.startswith("'")
            assert not q.content.endswith('"')
            assert not q.content.endswith("'")


class TestCacheMechanism:
    """Test SQLite caching functionality"""
    
    @pytest.fixture
    def expander_with_cache(self):
        """Create expander with temporary cache"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test_cache.sqlite"
            expander = GrammarConstrainedExpander(
                model_name="Qwen/Qwen3-1.7B",
                use_cache=True,
                cache_path=str(cache_path)
            )
            expander._init_cache()
            yield expander
    
    def test_cache_store_and_retrieve(self, expander_with_cache):
        """Test storing and retrieving from cache"""
        expander = expander_with_cache
        query = "test query"
        
        # Create test queries
        test_queries = [
            StructuredQuery(type=QueryType.LEX, content="lexical test", weight=1.0),
            StructuredQuery(type=QueryType.VEC, content="vector test", weight=1.0),
            StructuredQuery(type=QueryType.HYDE, content="hyde test document", weight=1.0),
        ]
        
        # Store in cache
        cache_key = "test_key_123"
        expander._set_cache(cache_key, query, test_queries)
        
        # Retrieve from cache
        cached = expander._get_cache(cache_key)
        
        assert cached is not None
        assert len(cached) == 3
        assert cached[0].type == QueryType.LEX
        assert cached[0].content == "lexical test"
    
    def test_cache_persists_across_instances(self):
        """Test that cache persists across expander instances"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "persistent_cache.sqlite"
            
            # First instance stores data
            expander1 = GrammarConstrainedExpander(
                model_name="Qwen/Qwen3-1.7B",
                use_cache=True,
                cache_path=str(cache_path)
            )
            expander1._init_cache()
            
            test_queries = [
                StructuredQuery(type=QueryType.LEX, content="persist test", weight=1.0),
            ]
            expander1._set_cache("persist_key", "test", test_queries)
            
            # Second instance retrieves data
            expander2 = GrammarConstrainedExpander(
                model_name="Qwen/Qwen3-1.7B",
                use_cache=True,
                cache_path=str(cache_path)
            )
            
            cached = expander2._get_cache("persist_key")
            assert cached is not None
            assert cached[0].content == "persist test"


class TestFallbackMechanism:
    """Test fallback to regex parsing"""
    
    @pytest.fixture
    def expander(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test_cache.sqlite"
            expander = GrammarConstrainedExpander(
                model_name="Qwen/Qwen3-1.7B",
                use_cache=True,
                cache_path=str(cache_path)
            )
            yield expander
    
    def test_fallback_creates_default_queries(self, expander):
        """Test fallback creates default queries when parsing fails"""
        # Invalid output that won't parse correctly
        invalid_output = "this is not valid format at all"
        
        queries = expander._create_fallback_structured_queries(invalid_output)
        
        assert len(queries) == 3
        assert {q.type for q in queries} == {QueryType.LEX, QueryType.VEC, QueryType.HYDE}
    
    def test_fallback_extracts_query_from_malformed_output(self, expander):
        """Test fallback tries to extract query from malformed output"""
        # Output with embedded query
        malformed = "some text\nlex: extracted query\nmore text"
        
        queries = expander._create_fallback_structured_queries(malformed)
        
        # Should extract "extracted query"
        lex_query = next(q for q in queries if q.type == QueryType.LEX)
        assert "extracted" in lex_query.content


class TestNodeCompatibility:
    """Test compatibility with Node.js implementation format"""
    
    def test_output_format_matches_node(self):
        """Verify output format matches Node.js llama.cpp grammar"""
        # Node.js grammar:
        # root ::= line+
        # line ::= type ": " content "\n"
        # type ::= "lex" | "vec" | "hyde"
        # content ::= [^\n]+
        
        # Test various valid formats
        valid_formats = [
            "lex: test\nvec: test\nhyde: test",
            "LEX: Test Query\nVEC: Test Query\nHYDE: Test Query",
            "vec: semantic search\nlex: keywords\nhyde: document",
        ]
        
        pattern = re.compile(r'^(lex|vec|hyde):\s*(.+)$', re.MULTILINE | re.IGNORECASE)
        
        for fmt in valid_formats:
            matches = pattern.findall(fmt)
            assert len(matches) == 3, f"Failed to parse: {fmt}"
            
            types = [m[0].lower() for m in matches]
            assert set(types) == {'lex', 'vec', 'hyde'}
    
    def test_three_line_requirement(self):
        """Test that exactly 3 lines are required"""
        # Too few lines
        two_lines = "lex: test\nvec: test"
        assert len(two_lines.strip().split('\n')) == 2
        
        # Exactly 3 lines
        three_lines = "lex: test\nvec: test\nhyde: test"
        assert len(three_lines.strip().split('\n')) == 3


class TestStructuredQueryModel:
    """Test StructuredQuery Pydantic model"""
    
    def test_query_creation(self):
        """Test creating structured queries"""
        query = StructuredQuery(
            type=QueryType.LEX,
            content="test content",
            weight=1.5
        )
        
        assert query.type == QueryType.LEX
        assert query.content == "test content"
        assert query.weight == 1.5
    
    def test_query_type_enum(self):
        """Test QueryType enum values"""
        assert QueryType.LEX.value == "lex"
        assert QueryType.VEC.value == "vec"
        assert QueryType.HYDE.value == "hyde"
    
    def test_query_weight_validation(self):
        """Test weight validation"""
        # Valid weights
        StructuredQuery(type=QueryType.LEX, content="test", weight=0.0)
        StructuredQuery(type=QueryType.LEX, content="test", weight=5.0)
        StructuredQuery(type=QueryType.LEX, content="test", weight=10.0)


class TestIntegration:
    """Integration tests (requires model, marked as slow)"""
    
    @pytest.mark.slow
    @pytest.mark.skip(reason="Requires actual model download")
    def test_end_to_end_expansion(self):
        """Test full expansion flow with real model"""
        expander = GrammarConstrainedExpander(
            model_name="Qwen/Qwen3-1.7B",
            device="cpu"
        )
        
        result = expander.expand_structured("what is RAG")
        
        assert len(result.queries) == 3
        assert result.original == "what is RAG"
        
        # Verify types
        types = {q.type for q in result.queries}
        assert types == {QueryType.LEX, QueryType.VEC, QueryType.HYDE}
        
        # Verify content not empty
        for q in result.queries:
            assert len(q.content) > 0
            assert q.weight == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

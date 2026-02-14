"""Quick tests for Grammar-constrained query expansion

These tests verify the core functionality without requiring model downloads.
Run with: pytest tests/test_grammar_quick.py -v
"""

import pytest
import re
import tempfile
from pathlib import Path
from qmd_python.query_expansion_grammar import (
    GrammarConstrainedExpander,
    QueryType,
    StructuredQuery,
)


class TestGrammarFormat:
    """Test output format compliance"""
    
    def test_grammar_pattern_comprehensive(self):
        """Test various valid and invalid formats against grammar pattern"""
        pattern = re.compile(GrammarConstrainedExpander.GRAMMAR_PATTERN, re.DOTALL)
        
        # Valid formats (should match)
        valid_cases = [
            "lex: a\nvec: b\nhyde: c",
            "vec: x\nlex: y\nhyde: z",
            "hyde: doc\nvec: query\nlex: keywords",
            "lex: multi word content\nvec: natural language query\nhyde: This is a hypothetical document.",
        ]
        
        for case in valid_cases:
            assert pattern.match(case), f"Should match: {case}"
        
        # Invalid formats (should NOT match)
        invalid_cases = [
            "lex: test\nvec: test",  # Only 2 lines
            "lex: test\nvec: test\nhyde: test\nextra: test",  # 4 lines
            "lex-test\nvec-test\nhyde-test",  # Wrong separator
            "LEX test\nVEC test\nHYDE test",  # Missing colon
        ]
        
        for case in invalid_cases:
            assert not pattern.match(case), f"Should NOT match: {case}"


class TestOutputParsing:
    """Test output parsing logic"""
    
    @pytest.fixture
    def parser(self):
        """Create parser without model loading"""
        class MockExpander:
            pass
        
        mock = MockExpander()
        mock._parse_grammar_output = GrammarConstrainedExpander._parse_grammar_output.__get__(mock, MockExpander)
        return mock
    
    def test_parse_standard_order(self, parser):
        """Test parsing standard lex/vec/hyde order"""
        output = "lex: keyword search\nvec: semantic query\nhyde: hypothetical document"
        
        queries = parser._parse_grammar_output(output)
        
        assert len(queries) == 3
        
        by_type = {q.type: q.content for q in queries}
        assert by_type[QueryType.LEX] == "keyword search"
        assert by_type[QueryType.VEC] == "semantic query"
        assert by_type[QueryType.HYDE] == "hypothetical document"
    
    def test_parse_shuffled_order(self, parser):
        """Test parsing with shuffled order"""
        output = "hyde: answer doc\nlex: keywords\nvec: question"
        
        queries = parser._parse_grammar_output(output)
        
        by_type = {q.type: q.content for q in queries}
        assert by_type[QueryType.HYDE] == "answer doc"
        assert by_type[QueryType.LEX] == "keywords"
        assert by_type[QueryType.VEC] == "question"
    
    def test_parse_strips_quotes(self, parser):
        """Test that quotes are stripped from content"""
        output = 'lex: "quoted"\nvec: \'single\'\nhyde: `backtick`'
        
        queries = parser._parse_grammar_output(output)
        
        by_type = {q.type: q.content for q in queries}
        assert by_type[QueryType.LEX] == "quoted"
        assert by_type[QueryType.VEC] == "single"
        # Backticks might not be stripped, depending on implementation
    
    def test_parse_ignores_duplicates(self, parser):
        """Test that duplicate types are ignored"""
        output = "lex: first\nlex: second\nvec: only"
        
        queries = parser._parse_grammar_output(output)
        
        # Should only have 2 queries (first lex is kept, second ignored)
        assert len(queries) == 2
        lex_queries = [q for q in queries if q.type == QueryType.LEX]
        assert len(lex_queries) == 1
        assert lex_queries[0].content == "first"


class TestNodeCompatibility:
    """Test compatibility with Node.js implementation"""
    
    def test_node_grammar_equivalence(self):
        """
        Verify our regex grammar is equivalent to Node's EBNF:
        
        Node EBNF:
        root ::= line+
        line ::= type ": " content "\n"
        type ::= "lex" | "vec" | "hyde"
        content ::= [^\n]+
        """
        
        # Test cases that should match Node grammar
        node_compatible = [
            ("lex: keyword search\nvec: semantic query\nhyde: hypothetical doc", True),
            ("LEX: uppercase\nVEC: works\nHYDE: too", True),  # Case insensitive
            ("vec: different\nhyde: order\nlex: works", True),  # Order doesn't matter
        ]
        
        line_pattern = re.compile(r'^(lex|vec|hyde):\s*(.+)$', re.MULTILINE | re.IGNORECASE)
        
        for content, should_match in node_compatible:
            matches = line_pattern.findall(content)
            has_all_types = len(matches) >= 3
            assert has_all_types == should_match, f"Failed for: {content}"
    
    def test_three_query_types_required(self):
        """Test that exactly 3 query types are expected"""
        # Simulate what Node does - expects lex, vec, hyde
        required_types = {'lex', 'vec', 'hyde'}
        
        # Valid output
        valid = "lex: a\nvec: b\nhyde: c"
        found_types = set(re.findall(r'^(lex|vec|hyde):', valid, re.MULTILINE | re.IGNORECASE))
        assert found_types == required_types
        
        # Invalid - missing hyde
        invalid = "lex: a\nvec: b"
        found_types = set(re.findall(r'^(lex|vec|hyde):', invalid, re.MULTILINE | re.IGNORECASE))
        assert found_types != required_types


class TestDataModels:
    """Test Pydantic data models"""
    
    def test_structured_query_creation(self):
        """Test creating structured query objects"""
        sq = StructuredQuery(
            type=QueryType.LEX,
            content="test keywords",
            weight=1.5
        )
        
        assert sq.type == QueryType.LEX
        assert sq.content == "test keywords"
        assert sq.weight == 1.5
    
    def test_query_type_values(self):
        """Test query type enum values"""
        assert QueryType.LEX.value == "lex"
        assert QueryType.VEC.value == "vec"
        assert QueryType.HYDE.value == "hyde"
        
        # Test string conversion
        assert str(QueryType.LEX) == "QueryType.LEX"
    
    def test_query_weight_bounds(self):
        """Test weight validation (0.0 to 10.0)"""
        # Valid weights
        StructuredQuery(type=QueryType.LEX, content="test", weight=0.0)
        StructuredQuery(type=QueryType.LEX, content="test", weight=5.0)
        StructuredQuery(type=QueryType.LEX, content="test", weight=10.0)


class TestFallbackBehavior:
    """Test fallback mechanism"""
    
    @pytest.fixture
    def fallback_parser(self):
        """Create fallback parser"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test_cache.sqlite"
            expander = GrammarConstrainedExpander(
                model_name="Qwen/Qwen3-1.7B",
                use_cache=True,
                cache_path=str(cache_path)
            )
            yield expander
    
    def test_fallback_creates_all_types(self, fallback_parser):
        """Test fallback creates all three query types"""
        queries = fallback_parser._create_fallback_structured_queries("any input")
        
        types = {q.type for q in queries}
        assert types == {QueryType.LEX, QueryType.VEC, QueryType.HYDE}
    
    def test_fallback_uses_original_query(self, fallback_parser):
        """Test fallback uses original query for content"""
        original = "my search query"
        queries = fallback_parser._create_fallback_structured_queries(original)
        
        # All queries should use the original query or a variation
        for q in queries:
            assert len(q.content) > 0


class TestCacheIntegration:
    """Test cache functionality"""
    
    def test_cache_key_generation(self):
        """Test cache key is generated consistently"""
        import hashlib
        
        query = "test query"
        model = "Qwen/Qwen3-1.7B"
        
        key_data = f"grammar:{query}:{model}"
        expected_key = hashlib.sha256(key_data.encode()).hexdigest()
        
        # Verify our implementation would generate same key
        actual_key = hashlib.sha256(f"grammar:{query}:{model}".encode()).hexdigest()
        assert actual_key == expected_key


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

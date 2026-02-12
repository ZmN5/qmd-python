"""Step definitions for query expansion feature tests"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from qmd_python.query_expansion import QueryExpander, ExpandedQuery
from qmd_python import EmbeddingModel

# Load scenarios
scenarios('query_expansion.feature')


# =============================================================================
# Given steps
# =============================================================================

@given(parsers.parse('a query expander with "{strategy}" strategy'), target_fixture='expander')
def given_query_expander(strategy: str):
    """Create a query expander with specified strategy"""
    return QueryExpander(strategy=strategy)


@given('indexed and embedded documents:', target_fixture='indexed_docs')
def given_indexed_and_embedded_docs(temp_db, temp_docs_dir, datatable):
    """Index and embed documents for testing"""
    temp_db.add_collection('test', str(temp_docs_dir))
    
    headers = datatable[0]
    for row in datatable[1:]:
        data = dict(zip(headers, row))
        doc_path = temp_docs_dir / data['path']
        doc_path.write_text(data['content'])
        temp_db.index_document('test', data['path'], data['content'])
    
    # Generate embeddings
    model = EmbeddingModel()
    from qmd_python.indexer import Indexer
    indexer = Indexer(temp_db, model)
    indexer.index_all()
    
    return temp_db


# =============================================================================
# When steps
# =============================================================================

@when(parsers.parse('I expand the query "{query}"'), target_fixture='expanded_queries')
def expand_query(expander, query: str):
    """Expand a query using the expander"""
    return expander.expand(query, num_variations=2)


@when(parsers.parse('I search with query expansion for "{query}"'), target_fixture='expansion_results')
def search_with_expansion(indexed_docs, query: str):
    """Search with query expansion enabled"""
    model = EmbeddingModel()
    expander = QueryExpander(strategy="simple")
    
    results = indexed_docs.hybrid_search(
        query, model, limit=5,
        query_expander=expander,
        num_expansions=2
    )
    return results


@when(parsers.parse('I search with expansion for {term}'), target_fixture='weighted_results')
def search_with_expansion_for_term(indexed_docs, term: str):
    """Search with expansion to test weighting"""
    model = EmbeddingModel()
    expander = QueryExpander(strategy="simple")
    
    results = indexed_docs.hybrid_search(
        term, model, limit=5,
        query_expander=expander
    )
    return results


@when(parsers.parse('I expand "{query}" twice'), target_fixture='cached_expansion')
def expand_twice(expander, query: str):
    """Expand the same query twice to test caching"""
    first = expander.expand(query, num_variations=2)
    second = expander.expand(query, num_variations=2)
    return {'first': first, 'second': second, 'cache_size': len(expander._cache)}


@when(parsers.parse('I search without expansion for "{query}"'), target_fixture='no_expansion_results')
def search_without_expansion(indexed_docs, query: str):
    """Search without query expansion"""
    model = EmbeddingModel()
    
    results = indexed_docs.hybrid_search(
        query, model, limit=5,
        query_expander=None
    )
    return results


# =============================================================================
# Then steps
# =============================================================================

@then('I should get the original query with 2x weight')
def check_original_query_weight(expanded_queries):
    """Verify original query has 2x weight"""
    original = expanded_queries[0]
    assert original.source == "original"
    assert original.weight == 2.0


@then('I should get at least 1 variation')
def check_has_variations(expanded_queries):
    """Verify at least one variation exists"""
    assert len(expanded_queries) >= 2  # Original + at least 1 variation


@then('all queries should be different')
def check_queries_different(expanded_queries):
    """Verify all queries are unique"""
    texts = [q.text.lower() for q in expanded_queries]
    assert len(texts) == len(set(texts)), "Queries should be unique"


@then(parsers.parse('one variation should contain "{word1}" or "{word2}"'))
def check_variation_contains(expanded_queries, word1: str, word2: str):
    """Check if any variation contains expected words"""
    variations = expanded_queries[1:]  # Skip original
    found = any(
        word1 in v.text.lower() or word2 in v.text.lower()
        for v in variations
    )
    assert found, f"No variation contains '{word1}' or '{word2}'"


@then(parsers.parse('both "{file1}" and "{file2}" should be in results'))
def check_both_files_in_results(expansion_results, file1: str, file2: str):
    """Verify both files appear in search results"""
    result_files = [r.document.filepath for r in expansion_results]
    assert any(file1 in f for f in result_files), f"{file1} not found in results"
    assert any(file2 in f for f in result_files), f"{file2} not found in results"


@then(parsers.parse('"{expected_first}" should rank higher than "{expected_second}"'))
def check_ranking_order(weighted_results, expected_first: str, expected_second: str):
    """Verify expected document ranks higher"""
    result_files = [r.document.filepath for r in weighted_results]
    
    first_idx = next((i for i, f in enumerate(result_files) if expected_first in f), None)
    second_idx = next((i for i, f in enumerate(result_files) if expected_second in f), None)
    
    assert first_idx is not None, f"{expected_first} not found"
    assert second_idx is not None, f"{expected_second} not found"
    assert first_idx < second_idx, f"{expected_first} should rank higher than {expected_second}"


@then('I should still get the original query')
def check_original_preserved(expanded_queries):
    """Verify original query is always present"""
    assert len(expanded_queries) >= 1
    assert expanded_queries[0].source == "original"


@then('the second expansion should use cache')
def check_cache_used(cached_expansion):
    """Verify cache was used for second expansion"""
    assert cached_expansion['cache_size'] >= 1
    # Results should be identical
    first_texts = [q.text for q in cached_expansion['first']]
    second_texts = [q.text for q in cached_expansion['second']]
    assert first_texts == second_texts


@then('I should get results from hybrid search')
def check_hybrid_results(no_expansion_results):
    """Verify hybrid search returns results"""
    assert len(no_expansion_results) > 0

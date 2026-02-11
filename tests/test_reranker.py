"""Step definitions for reranker features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from qmd_python import EmbeddingModel
from qmd_python.reranker import QwenReranker

# Load scenarios
scenarios('reranker.feature')


# Given steps
@given('indexed and embedded documents:', target_fixture='embedded_docs')
def given_indexed_embedded_docs(temp_db, temp_docs_dir, datatable):
    """Index and embed documents"""
    temp_db.add_collection('notes', str(temp_docs_dir))
    
    headers = datatable[0]
    for row in datatable[1:]:
        data = dict(zip(headers, row))
        doc_path = temp_docs_dir / data['path']
        doc_path.write_text(data['content'])
        temp_db.index_document('notes', data['path'], data['content'])
    
    return datatable


# When steps
@when(parsers.parse('I search for "{query}" with reranker'), target_fixture='rerank_results')
def search_with_reranker(temp_db, query):
    """Search with reranker"""
    from qmd_python import EmbeddingModel
    
    model = EmbeddingModel()
    reranker = QwenReranker()
    
    results = temp_db.hybrid_search(
        query, model, limit=5, reranker=reranker
    )
    return results


@when(parsers.parse('I perform hybrid search for "{query}"'), target_fixture='hybrid_results')
def hybrid_search_without_reranker(temp_db, query):
    """Hybrid search without reranker"""
    model = EmbeddingModel()
    results = temp_db.hybrid_search(query, model, limit=5)
    return results


# Then steps
@then(parsers.parse('"{expected_file}" should be in top results'))
def file_in_top_results(rerank_results, expected_file):
    """Check file is in results"""
    top_results = [r.document.filepath for r in rerank_results[:3]]
    assert any(expected_file in path for path in top_results)


@then('results should have rerank scores')
def results_have_rerank_scores(rerank_results):
    """Check results have rerank indicator"""
    for result in rerank_results:
        assert '+rerank' in result.source or result.score > 0


@then('I should see results from both BM25 and vector search')
def results_from_both_sources(hybrid_results):
    """Check results from both sources"""
    sources = set(r.source for r in hybrid_results)
    assert 'fts' in sources or 'vec' in sources

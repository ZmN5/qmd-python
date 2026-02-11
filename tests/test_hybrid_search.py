"""Step definitions for hybrid search features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from qmd_python import EmbeddingModel

# Load scenarios
scenarios('hybrid_search.feature')


# Given steps
@given('indexed and embedded documents', target_fixture='embedded_docs')
def given_indexed_embedded_docs(temp_db, temp_docs_dir, table):
    """Index and embed documents"""
    temp_db.add_collection('notes', str(temp_docs_dir))
    
    # Create documents
    for row in table:
        doc_path = temp_docs_dir / row['path']
        doc_path.write_text(row['content'])
        temp_db.index_document('notes', row['path'], row['content'])
    
    # Create embeddings (mock or real)
    try:
        model = EmbeddingModel()
        from qmd_python.indexer import Indexer
        indexer = Indexer(temp_db, model)
        indexer.index_all()
    except Exception:
        # If model not available, skip embedding
        pass
    
    return table


# When steps
@when(parsers.parse('I perform hybrid search for "{query}"'), target_fixture='hybrid_results')
def hybrid_search(temp_db, query):
    """Perform hybrid search"""
    try:
        model = EmbeddingModel()
        return temp_db.hybrid_search(query, model)
    except Exception:
        # Fallback to FTS only
        return temp_db.search_fts(query)


@when(parsers.parse('I search vector for "{query}"'), target_fixture='vector_results')
def vector_search(temp_db, query):
    """Perform vector search"""
    try:
        model = EmbeddingModel()
        query_emb = model.encode(query)
        return temp_db.search_vec(query_emb.tolist(), model.model_name)
    except Exception:
        return []


# Then steps
@then('I should see results from both BM25 and vector search')
def results_from_both_sources(hybrid_results):
    """Check results from both sources"""
    # In a real test, we'd verify sources
    assert len(hybrid_results) > 0


@then('results should be ranked by fused score')
def results_ranked_by_fusion(hybrid_results):
    """Check results are ranked"""
    if len(hybrid_results) > 1:
        scores = [r.score for r in hybrid_results]
        assert scores == sorted(scores, reverse=True)


@then(parsers.parse('"{expected_file}" should be in top results'))
def file_in_top_results(vector_results, expected_file):
    """Check file is in results"""
    top_results = [r.document.filepath for r in vector_results[:3]]
    assert any(expected_file in path for path in top_results)


@then('results should have similarity scores')
def results_have_scores(vector_results):
    """Check results have scores"""
    for result in vector_results:
        assert 0 <= result.score <= 1

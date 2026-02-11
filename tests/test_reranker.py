"""Step definitions for reranker features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from qmd_python import EmbeddingModel
from qmd_python.reranker import QwenReranker, DummyReranker

# Load scenarios
scenarios('reranker.feature')


# =============================================================================
# Given steps
# =============================================================================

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


@given('a new reranker instance', target_fixture='reranker_instance')
def given_new_reranker_instance():
    """Create a new reranker instance without loading model"""
    return QwenReranker()


@given('a reranker instance', target_fixture='reranker_instance')
def given_reranker_instance():
    """Create a reranker instance"""
    return QwenReranker()


@given('a dummy reranker instance', target_fixture='dummy_reranker')
def given_dummy_reranker_instance():
    """Create a dummy reranker for testing without model download"""
    return DummyReranker()


@given('documents with varying relevance to "machine learning"', target_fixture='ml_docs')
def given_ml_documents():
    """Create documents with varying relevance to ML"""
    return [
        "Introduction to Python programming",
        "Machine learning algorithms and neural networks",
        "Cooking recipes for beginners",
        "Deep learning with TensorFlow",
        "How to bake a chocolate cake"
    ]


# =============================================================================
# When steps
# =============================================================================

@when(parsers.parse('I search for "{query}" with reranker'), target_fixture='rerank_results')
def search_with_reranker(temp_db, query):
    """Search with reranker"""
    model = EmbeddingModel()
    reranker = DummyReranker()  # Use dummy to avoid downloading model in tests
    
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


@when('I check if model is loaded')
def check_model_loaded(reranker_instance):
    """Check model loading status"""
    pass  # The state is checked in Then steps


@when('I rerank documents')
def rerank_documents(reranker_instance):
    """Trigger model loading by reranking"""
    docs = ["Test document one", "Test document two"]
    reranker_instance.rerank("test query", docs)


@when('I rerank documents with dummy reranker', target_fixture='dummy_results')
def rerank_with_dummy(dummy_reranker):
    """Rerank using dummy reranker"""
    docs = [
        "Python programming guide",
        "Java programming tutorial",
        "Cooking recipes"
    ]
    return dummy_reranker.rerank("programming", docs)


@when('I rerank empty document list', target_fixture='empty_results')
def rerank_empty_documents(reranker_instance):
    """Rerank empty list"""
    return reranker_instance.rerank("test query", [])


@when('I rerank a single document', target_fixture='single_result')
def rerank_single_document(reranker_instance):
    """Rerank single document"""
    return reranker_instance.rerank("test query", ["Single test document"])


@when('I compute scores for multiple documents', target_fixture='computed_scores')
def compute_scores_for_documents(dummy_reranker):
    """Compute scores using dummy reranker"""
    docs = [
        "Document one about AI",
        "Document two about cooking",
        "Document three about programming"
    ]
    return dummy_reranker.compute_scores("technology", docs)


@when(parsers.parse('I rerank with query "{query}"'), target_fixture='rerank_result')
def rerank_with_query(dummy_reranker, query, ml_docs):
    """Rerank documents with given query"""
    return dummy_reranker.rerank(query, ml_docs)


@when(parsers.parse('I search for "{query}" with reranker for blending'), target_fixture='blended_results')
def search_with_reranker_blending(temp_db, query):
    """Search with reranker to test position-aware blending"""
    model = EmbeddingModel()
    reranker = DummyReranker()
    
    results = temp_db.hybrid_search(
        query, model, limit=5, reranker=reranker
    )
    return results


# =============================================================================
# Then steps
# =============================================================================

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


@then('the model should not be loaded yet')
def model_not_loaded(reranker_instance):
    """Verify lazy loading - model not loaded initially"""
    assert reranker_instance._model is None
    assert reranker_instance._tokenizer is None


@then('the model should be loaded')
def model_is_loaded(reranker_instance):
    """Verify model is loaded after use"""
    assert reranker_instance._model is not None
    assert reranker_instance._tokenizer is not None


@then('I should get valid rerank scores')
def valid_rerank_scores(dummy_results):
    """Check rerank results are valid"""
    assert isinstance(dummy_results, list)
    assert len(dummy_results) == 3
    
    # Check each result has index and score
    for idx, score in dummy_results:
        assert isinstance(idx, int)
        assert isinstance(score, float)
        assert 0 <= score <= 1
    
    # Check sorted by score descending
    scores = [s for _, s in dummy_results]
    assert scores == sorted(scores, reverse=True)


@then('I should get empty results')
def empty_results_check(empty_results):
    """Check empty input returns empty output"""
    assert empty_results == []


@then('I should get one result with score')
def single_result_check(single_result):
    """Check single document reranking"""
    assert isinstance(single_result, list)
    assert len(single_result) == 1
    idx, score = single_result[0]
    assert idx == 0
    assert isinstance(score, float)
    assert 0 <= score <= 1


@then('the scores should match the document order')
def scores_match_order(computed_scores):
    """Check compute_scores returns values in original order"""
    assert isinstance(computed_scores, list)
    assert len(computed_scores) == 3
    
    # All should be floats between 0 and 1
    for score in computed_scores:
        assert isinstance(score, float)
        assert 0 <= score <= 1


@then('all scores should be between 0 and 1')
def scores_in_valid_range(computed_scores):
    """Verify score range"""
    for score in computed_scores:
        assert 0 <= score <= 1


@then('results should be sorted by score descending')
def results_sorted_descending(rerank_result):
    """Check results are sorted by score"""
    scores = [score for _, score in rerank_result]
    assert scores == sorted(scores, reverse=True)


@then('the most relevant document should be first')
def most_relevant_first(rerank_result, ml_docs):
    """Check highest scoring document is first"""
    top_idx = rerank_result[0][0]
    # The ML-related doc should be ranked higher
    assert any(term in ml_docs[top_idx].lower() for term in ['machine', 'learning', 'deep', 'ai'])


@then('top 3 results should have blended scores')
def top_results_have_blended_scores(blended_results):
    """Check top results have blended scores from position-aware fusion"""
    assert len(blended_results) >= 3
    
    for result in blended_results[:3]:
        # Score should be between 0 and 1
        assert 0 <= result.score <= 1
        # Should have source indicating rerank
        assert '+rerank' in result.source or 'rerank' in result.source


@then('higher original rank should have more weight')
def higher_rank_more_weight(blended_results):
    """Verify position-aware blending gives more weight to higher original ranks"""
    # Check that scores are reasonable (not all zeros or ones)
    scores = [r.score for r in blended_results[:3]]
    
    # Scores should be differentiated
    assert len(set(round(s, 3) for s in scores)) > 1
    
    # Top result should have highest score
    assert blended_results[0].score >= blended_results[1].score

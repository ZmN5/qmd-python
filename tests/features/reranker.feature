Feature: Reranker
  As a user
  I want to rerank search results using a cross-encoder
  So that I get more relevant results

  Scenario: Reranker improves search results
    Given indexed and embedded documents:
      | path         | content                              |
      | python.md    | Python programming guide             |
      | java.md      | Java programming tutorial            |
      | cooking.md   | Python snake cooking recipes         |
    When I search for "programming" with reranker
    Then "python.md" should be in top results
    And results should have rerank scores

  Scenario: Hybrid search without reranker
    Given indexed and embedded documents:
      | path         | content                    |
      | doc1.md      | Machine learning basics    |
      | doc2.md      | Deep learning guide        |
    When I perform hybrid search for "neural networks"
    Then I should see results from both BM25 and vector search

  Scenario: Reranker uses lazy loading
    Given a new reranker instance
    When I check if model is loaded
    Then the model should not be loaded yet
    When I rerank documents
    Then the model should be loaded

  Scenario: Dummy reranker works without model download
    Given a dummy reranker instance
    When I rerank documents with dummy reranker
    Then I should get valid rerank scores

  Scenario: Reranker handles empty documents gracefully
    Given a reranker instance
    When I rerank empty document list
    Then I should get empty results

  Scenario: Reranker handles single document
    Given a reranker instance
    When I rerank a single document
    Then I should get one result with score

  Scenario: Compute scores returns values in original order
    Given a dummy reranker instance
    When I compute scores for multiple documents
    Then the scores should match the document order
    And all scores should be between 0 and 1

  Scenario: Reranker sorts results by relevance
    Given a dummy reranker instance
    And documents with varying relevance to "machine learning"
    When I rerank with query "machine learning"
    Then results should be sorted by score descending
    And the most relevant document should be first

  Scenario: Position-aware blending preserves high-ranked results
    Given indexed and embedded documents:
      | path         | content                              |
      | doc_a.md     | Artificial intelligence and deep learning |
      | doc_b.md     | Basic cooking recipes                |
      | doc_c.md     | Machine learning fundamentals        |
    When I search for "AI learning" with reranker
    Then top 3 results should have blended scores
    And higher original rank should have more weight

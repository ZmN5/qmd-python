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

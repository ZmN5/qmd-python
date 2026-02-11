Feature: Hybrid Search
  As a user
  I want to combine keyword and semantic search
  So that I get the best search results

  Scenario: RRF fusion combines results
    Given indexed and embedded documents:
      | path         | content                              |
      | ai.md        | Artificial Intelligence overview     |
      | ml.md        | Machine Learning basics              |
      | dl.md        | Deep Learning neural networks        |
    When I perform hybrid search for "neural networks AI"
    Then I should see results from both BM25 and vector search
    And results should be ranked by fused score

  Scenario: Vector search finds semantic matches
    Given indexed and embedded documents:
      | path         | content                    |
      | car.md       | Automobile transportation  |
      | bike.md      | Bicycle transportation     |
      | plane.md     | Airplane transportation    |
    When I search vector for "vehicle"
    Then "car.md" should be in top results
    And results should have similarity scores

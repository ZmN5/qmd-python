Feature: CLI Rerank Options
  As a user
  I want to use reranker options from the command line
  So that I can improve search results easily

  Scenario: Query with --rerank flag
    Given a QMD collection with documents exists
    When I run "qmd query 'machine learning' --rerank"
    Then the command should succeed
    And output should indicate reranker is being used

  Scenario: Query with custom rerank model
    Given a QMD collection with documents exists
    When I run "qmd query 'search query' --rerank --rerank-model 'BAAI/bge-reranker-base'"
    Then the command should succeed
    And the custom model should be loaded

  Scenario: Query without rerank flag
    Given a QMD collection with documents exists
    When I run "qmd query 'search query'"
    Then the command should succeed
    And reranker should not be used

  Scenario: Query with rerank but model fails to load
    Given a QMD collection with documents exists
    When I run "qmd query 'search query' --rerank --rerank-model 'invalid-model-name'"
    Then the command should succeed
    And output should indicate fallback to hybrid search

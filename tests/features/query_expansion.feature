Feature: Query Expansion
  As a user
  I want to search with query expansion using local LLM
  So that I get better recall on relevant documents

  Scenario: Query expansion uses local LLM model
    Given a query expander with "llm" strategy using "Qwen/Qwen3-1.7B"
    When I expand the query "authentication flow"
    Then I should get the original query with 2x weight
    And I should get at least 1 LLM-generated variation
    And all queries should be different

  Scenario: Query expansion with synonym fallback
    Given a query expander with "simple" strategy
    When I expand the query "deployment guide"
    Then one variation should contain "deploy" or "release"

  Scenario: Parallel multi-query retrieval with LLM expansion
    Given indexed and embedded documents:
      | path         | content                              |
      | auth.md      | Authentication and login process     |
      | login.md     | User sign in workflow                |
      | deploy.md    | Deployment guide for production      |
    When I search with LLM query expansion for "authentication"
    Then both "auth.md" and "login.md" should be in results

  Scenario: Original query gets higher weight than expansions
    Given indexed and embedded documents:
      | path         | content                              |
      | exact.md     | Exact match for query                |
      | related.md   | Related but not exact                |
    When I search with expansion for exact term
    Then "exact.md" should rank higher than "related.md"

  Scenario: LLM cache prevents repeated expansion
    Given a query expander with "llm" strategy using "Qwen/Qwen3-1.7B"
    When I expand "machine learning" twice
    Then the second expansion should use cache

  Scenario: Persistent cache stores expansions
    Given a query expander with cache enabled
    When I expand "authentication flow" and clear memory cache
    Then the expansion should be retrieved from persistent cache

  Scenario: Query expansion handles edge cases
    Given a query expander with "llm" strategy
    When I expand a nonsense query "xyz123abc"
    Then I should still get the original query

  Scenario: Hybrid strategy combines LLM and synonyms
    Given a query expander with "hybrid" strategy
    When I expand the query "configuration settings"
    Then I should get LLM variations or synonym variations

  Scenario: Query expansion without LLM (simple mode)
    Given indexed and embedded documents:
      | path         | content                              |
      | doc1.md      | Machine learning basics              |
      | doc2.md      | Deep learning guide                  |
    When I search with simple expansion for "neural networks"
    Then I should get results from hybrid search

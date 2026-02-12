Feature: Query Expansion
  As a user
  I want to search with query expansion
  So that I get better recall on relevant documents

  Scenario: Query expansion generates multiple variations
    Given a query expander with "simple" strategy
    When I expand the query "authentication flow"
    Then I should get the original query with 2x weight
    And I should get at least 1 variation
    And all queries should be different

  Scenario: Query expansion with synonym replacement
    Given a query expander with "simple" strategy
    When I expand the query "deployment guide"
    Then one variation should contain "deploy" or "release"

  Scenario: Parallel multi-query retrieval
    Given indexed and embedded documents:
      | path         | content                              |
      | auth.md      | Authentication and login process     |
      | login.md     | User sign in workflow                |
      | deploy.md    | Deployment guide for production      |
    When I search with query expansion for "authentication"
    Then both "auth.md" and "login.md" should be in results

  Scenario: Original query gets higher weight
    Given indexed and embedded documents:
      | path         | content                              |
      | exact.md     | Exact match for query                |
      | related.md   | Related but not exact                |
    When I search with expansion for exact term
    Then "exact.md" should rank higher than "related.md"

  Scenario: Query expansion with no matches
    Given a query expander with "simple" strategy
    When I expand a nonsense query "xyz123abc"
    Then I should still get the original query

  Scenario: Cache prevents repeated expansion
    Given a query expander with "simple" strategy
    When I expand "machine learning" twice
    Then the second expansion should use cache

  Scenario: Hybrid search without expansion
    Given indexed and embedded documents:
      | path         | content                              |
      | doc1.md      | Machine learning basics              |
      | doc2.md      | Deep learning guide                  |
    When I search without expansion for "neural networks"
    Then I should get results from hybrid search

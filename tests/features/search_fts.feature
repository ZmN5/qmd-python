Feature: Full-text Search
  As a user
  I want to search documents using keywords
  So that I can find relevant information quickly

  Scenario: Search for exact keyword match
    Given indexed documents:
      | path         | content                    |
      | ai.md        | Artificial Intelligence    |
      | ml.md        | Machine Learning           |
      | web.md       | Web Development            |
    When I search for "machine"
    Then I should see 1 result
    And the first result should be "ml.md"
    And the score should be greater than 0.5

  Scenario: Search with multiple keywords
    Given indexed documents:
      | path         | content                           |
      | python.md    | Python programming language       |
      | java.md      | Java programming language         |
      | ruby.md      | Ruby programming language         |
    When I search for "programming language"
    Then I should see 3 results
    And all results should contain "programming" or "language"

  Scenario: Search with no results
    Given indexed documents:
      | path         | content                    |
      | doc1.md      | Hello world                |
    When I search for "nonexistent"
    Then I should see 0 results

  Scenario: Search with limit
    Given 10 indexed documents about "Python"
    When I search for "Python" with limit 5
    Then I should see at most 5 results

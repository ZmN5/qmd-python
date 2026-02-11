Feature: Document Collection Management
  As a user
  I want to manage document collections
  So that I can organize my documents

  Scenario: Add a new collection
    Given the store is empty
    When I add a collection named "notes" with path "./test_docs"
    Then the collection "notes" should exist
    And the collection should have path "./test_docs"

  Scenario: List all collections
    Given I have collections:
      | name     | path         |
      | notes    | ./notes      |
      | docs     | ./documents  |
    When I list all collections
    Then I should see 2 collections
    And I should see collection "notes"
    And I should see collection "docs"

  Scenario: Remove a collection
    Given I have a collection named "temp" with path "./temp"
    When I remove the collection "temp"
    Then the collection "temp" should not exist

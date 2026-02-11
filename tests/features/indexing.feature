Feature: Document Indexing
  As a user
  I want to index my documents
  So that I can search them later

  Scenario: Index a single document
    Given a collection "notes" exists
    And a document "hello.md" with content:
      """
      # Hello World
      This is a test document.
      """
    When I index the document
    Then the document should be indexed
    And the document title should be "Hello World"

  Scenario: Index documents with duplicate content
    Given a collection "notes" exists
    And a document "doc1.md" with content "Test content"
    And a document "doc2.md" with content "Test content"
    When I index both documents
    Then both documents should share the same content hash

  Scenario: Update existing document
    Given a collection "notes" exists
    And a document "update.md" with content "Original content" is indexed
    When I update the document with content "Updated content"
    Then the document should have new content hash
    And the old content should be deactivated

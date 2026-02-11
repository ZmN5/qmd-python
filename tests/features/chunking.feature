Feature: Document Chunking
  As a user
  I want documents to be chunked for better embedding
  So that long documents can be searched effectively

  Scenario: Small document not chunked
    Given a document with 500 characters
    When I chunk the document
    Then I should get 1 chunk
    And the chunk should contain all content

  Scenario: Large document chunked
    Given a document with 5000 characters
    When I chunk the document with max 1000 chars and overlap 100
    Then I should get multiple chunks
    And chunks should have 100 character overlap

  Scenario: Chunk at sentence boundary
    Given a document with content:
      """
      First sentence here. Second sentence here.
      Third sentence here.
      """
    When I chunk the document
    Then chunks should break at sentence boundaries when possible

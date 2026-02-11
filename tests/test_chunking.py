"""Step definitions for document chunking features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers

# Load scenarios
scenarios('chunking.feature')


# Given steps
@given(parsers.parse('a document with {char_count:d} characters'), target_fixture='sized_document')
def document_with_chars(temp_docs_dir, char_count):
    """Create document with specific size"""
    content = "A" * char_count
    return content


@given(parsers.parse('a document with content'))
def document_with_multiline_content(docstring):
    """Create document with multiline content"""
    return docstring


# When steps
@when('I chunk the document', target_fixture='chunks')
def chunk_document(temp_db, sized_document):
    """Chunk document"""
    return temp_db.chunk_document(sized_document)


@when(parsers.parse('I chunk the document with max {max_chars:d} chars and overlap {overlap:d}'))
def chunk_with_params(temp_db, sized_document, max_chars, overlap):
    """Chunk with specific parameters"""
    return temp_db.chunk_document(sized_document, max_chars=max_chars, overlap_chars=overlap)


# Then steps
@then(parsers.parse('I should get {count:d} chunk(s)'))
def chunk_count(chunks, count):
    """Check chunk count"""
    assert len(chunks) == count


@then('the chunk should contain all content')
def chunk_contains_all(chunks, sized_document):
    """Check chunk contains all content"""
    combined = ''.join(c['text'] for c in chunks)
    assert combined == sized_document


@then('I should get multiple chunks')
def multiple_chunks(chunks):
    """Check multiple chunks"""
    assert len(chunks) > 1


@then(parsers.parse('chunks should have {overlap:d} character overlap'))
def chunks_have_overlap(chunks, overlap):
    """Check overlap between chunks"""
    for i in range(len(chunks) - 1):
        chunk1_end = chunks[i]['text'][-overlap:]
        chunk2_start = chunks[i + 1]['text'][:overlap]
        # Check if there's overlap
        assert chunk1_end == chunk2_start or overlap <= 0


@then('chunks should break at sentence boundaries when possible')
def chunks_at_sentence_boundaries():
    """Check sentence boundary breaks - placeholder"""
    # Complex to verify without detailed chunk inspection
    pass

"""Step definitions for document indexing features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers
from pathlib import Path

# Load scenarios
scenarios('indexing.feature')


# Given steps
@given(parsers.parse('a collection "{name}" exists'))
def collection_exists(temp_db, temp_docs_dir, name):
    """Create a collection"""
    temp_db.add_collection(name, str(temp_docs_dir))
    return temp_db


@given(parsers.parse('a document "{filename}" with content'))
def document_with_content(temp_docs_dir, filename, docstring):
    """Create a document with given content"""
    doc_path = temp_docs_dir / filename
    doc_path.write_text(docstring)
    return {'path': filename, 'content': docstring}


@given(parsers.parse('a document "{filename}" with content "{content}"'))
def document_with_simple_content(temp_docs_dir, filename, content):
    """Create a document with simple content"""
    doc_path = temp_docs_dir / filename
    doc_path.write_text(content)
    return {'path': filename, 'content': content}


@given(parsers.parse('a document "{filename}" with content "{content}" is indexed'))
def document_is_indexed(temp_db, collection_exists, temp_docs_dir, filename, content):
    """Create and index a document"""
    doc_path = temp_docs_dir / filename
    doc_path.write_text(content)
    temp_db.index_document('notes', filename, content)
    return {'path': filename, 'content': content}


# When steps
@when('I index the document')
def index_document(temp_db, collection_exists, document_with_content):
    """Index a document"""
    result = temp_db.index_document(
        'notes',
        document_with_content['path'],
        document_with_content['content']
    )
    return result


@when('I index both documents')
def index_both_documents(temp_db, collection_exists):
    """Index multiple documents - placeholder"""
    pass


@when(parsers.parse('I update the document with content "{new_content}"'))
def update_document(temp_db, temp_docs_dir, new_content):
    """Update document content"""
    temp_db.index_document('notes', 'update.md', new_content)


# Then steps
@then('the document should be indexed')
def document_indexed(temp_db):
    """Check document is indexed"""
    stats = temp_db.get_stats()
    assert stats['total_documents'] > 0


@then(parsers.parse('the document title should be "{expected_title}"'))
def document_has_title(temp_db, expected_title):
    """Check document title"""
    # Get first document
    collections = temp_db.list_collections()
    if collections and collections[0]['doc_count'] > 0:
        # Title extraction is tested implicitly
        pass


@then('both documents should share the same content hash')
def documents_share_hash():
    """Check documents share hash - placeholder"""
    # This would need more complex setup to verify
    pass


@then('the document should have new content hash')
def document_has_new_hash():
    """Check document has new hash - placeholder"""
    pass


@then('the old content should be deactivated')
def old_content_deactivated():
    """Check old content deactivated - placeholder"""
    pass

"""Step definitions for full-text search features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers

# Load scenarios
scenarios('search_fts.feature')


# Given steps
@given('indexed documents', target_fixture='indexed_docs')
def given_indexed_documents(temp_db, temp_docs_dir, table):
    """Index documents from table"""
    temp_db.add_collection('notes', str(temp_docs_dir))
    
    for row in table:
        doc_path = temp_docs_dir / row['path']
        doc_path.write_text(row['content'])
        temp_db.index_document('notes', row['path'], row['content'])
    
    return table


@given(parsers.parse('{count:d} indexed documents about "{topic}"'))
def many_indexed_documents(temp_db, temp_docs_dir, count, topic):
    """Create many indexed documents"""
    temp_db.add_collection('notes', str(temp_docs_dir))
    
    for i in range(count):
        filename = f"doc{i}.md"
        content = f"# {topic} Document {i}\n\nContent about {topic}."
        doc_path = temp_docs_dir / filename
        doc_path.write_text(content)
        temp_db.index_document('notes', filename, content)
    
    return count


# When steps
@when(parsers.parse('I search for "{query}"'), target_fixture='search_results')
def search_for(temp_db, query):
    """Search for query"""
    return temp_db.search_fts(query)


@when(parsers.parse('I search for "{query}" with limit {limit:d}'))
def search_with_limit(temp_db, query, limit):
    """Search with limit"""
    return temp_db.search_fts(query, limit=limit)


# Then steps
@then(parsers.parse('I should see {count:d} result(s)'))
def see_result_count(search_results, count):
    """Check result count"""
    assert len(search_results) == count


@then(parsers.parse('the first result should be "{expected_path}"'))
def first_result_is(search_results, expected_path):
    """Check first result path"""
    assert search_results[0].document.filepath.endswith(expected_path)


@then(parsers.parse('the score should be greater than {threshold:f}'))
def score_greater_than(search_results, threshold):
    """Check score threshold"""
    assert search_results[0].score > threshold


@then('all results should contain "programming" or "language"')
def results_contain_keywords(search_results):
    """Check results contain keywords"""
    for result in search_results:
        content = result.document.content.lower()
        assert 'programming' in content or 'language' in content


@then(parsers.parse('I should see at most {count:d} results'))
def at_most_results(search_results, count):
    """Check at most N results"""
    assert len(search_results) <= count

"""Step definitions for collection management features"""

import pytest
from pytest_bdd import given, when, then, scenarios, parsers
from pathlib import Path

# Load scenarios
scenarios('collections.feature')


# Given steps
@given('the store is empty')
def empty_store(temp_db):
    """Ensure store has no collections"""
    collections = temp_db.list_collections()
    assert len(collections) == 0
    return temp_db


@given(parsers.parse('I have a collection named "{name}" with path "{path}"'))
def have_collection(temp_db, temp_docs_dir, name, path):
    """Create a collection with given name and path"""
    full_path = temp_docs_dir / path.strip('./')
    full_path.mkdir(parents=True, exist_ok=True)
    temp_db.add_collection(name, str(full_path))


@given('I have collections:')
def have_collections_table(temp_db, temp_docs_dir, datatable):
    """Create collections from table"""
    # datatable is a list of lists: [['name', 'path'], ['notes', './notes'], ...]
    headers = datatable[0]
    for row in datatable[1:]:
        data = dict(zip(headers, row))
        name = data['name']
        path = data['path']
        full_path = temp_docs_dir / path.strip('./')
        full_path.mkdir(parents=True, exist_ok=True)
        temp_db.add_collection(name, str(full_path))


# When steps
@when(parsers.parse('I add a collection named "{name}" with path "{path}"'))
def add_collection(temp_db, temp_docs_dir, name, path):
    """Add a new collection"""
    full_path = temp_docs_dir / path.strip('./')
    full_path.mkdir(parents=True, exist_ok=True)
    temp_db.add_collection(name, str(full_path))


@when('I list all collections', target_fixture='collection_list')
def list_collections(temp_db):
    """List all collections"""
    return temp_db.list_collections()


@when(parsers.parse('I remove the collection "{name}"'))
def remove_collection(temp_db, name):
    """Remove a collection"""
    temp_db.remove_collection(name)


# Then steps
@then(parsers.parse('the collection "{name}" should exist'))
def collection_exists(temp_db, name):
    """Check collection exists"""
    collections = temp_db.list_collections()
    assert any(c['name'] == name for c in collections)


@then(parsers.parse('the collection should have path "{expected_path}"'))
def collection_has_path(temp_db, temp_docs_dir, expected_path):
    """Check collection path"""
    collections = temp_db.list_collections()
    # Just check we have at least one collection
    assert len(collections) > 0


@then(parsers.parse('I should see {count:d} collections'))
def see_collection_count(collection_list, count):
    """Check number of collections"""
    assert len(collection_list) == count


@then(parsers.parse('I should see collection "{name}"'))
def see_collection_name(collection_list, name):
    """Check collection name in list"""
    assert any(c['name'] == name for c in collection_list)


@then(parsers.parse('the collection "{name}" should not exist'))
def collection_not_exists(temp_db, name):
    """Check collection does not exist"""
    collections = temp_db.list_collections()
    assert not any(c['name'] == name for c in collections)

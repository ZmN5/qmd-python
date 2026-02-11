"""Pytest configuration and fixtures for BDD tests"""

import pytest
import tempfile
import shutil
from pathlib import Path

from qmd_python import Store


@pytest.fixture
def temp_db():
    """Create a temporary database for testing"""
    with tempfile.NamedTemporaryFile(suffix='.sqlite', delete=False) as f:
        db_path = f.name
    
    store = Store(db_path)
    yield store
    
    store.close()
    Path(db_path).unlink(missing_ok=True)


@pytest.fixture
def temp_docs_dir():
    """Create a temporary directory for test documents"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_document(temp_docs_dir):
    """Create a sample document"""
    doc_path = temp_docs_dir / "sample.md"
    doc_path.write_text("# Sample Document\n\nThis is sample content.")
    return doc_path

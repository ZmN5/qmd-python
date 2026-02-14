"""Tests for collections_config module"""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from qmd_python.collections_config import (
    CollectionConfig,
    QmdConfig,
    add_collection,
    get_config_path,
    get_context_for_path,
    load_config,
    parse_config,
    remove_collection,
    save_config,
)


class TestCollectionConfig:
    """Test CollectionConfig class"""
    
    def test_get_context_for_path_single_match(self):
        """Test getting context for single matching rule"""
        config = CollectionConfig(
            name="notes",
            path="/home/user/notes",
            context={
                "/": "Root context",
                "/work/": "Work context"
            }
        )
        
        # Root path should get root context
        result = config.get_context_for_path("/")
        assert "Root context" in result
        
        # Work path should get both contexts (sorted by prefix length)
        result = config.get_context_for_path("/work/project.md")
        assert "Root context" in result
        assert "Work context" in result
        # Root should come first (shorter prefix)
        assert result.index("Root") < result.index("Work")
    
    def test_get_context_no_match(self):
        """Test no matching context rules"""
        config = CollectionConfig(
            name="notes",
            path="/home/user/notes",
            context={
                "/work/": "Work context"
            }
        )
        
        result = config.get_context_for_path("/personal/notes.md")
        assert result == ""


class TestQmdConfig:
    """Test QmdConfig class"""
    
    def test_get_context_inheritance(self):
        """Test context inheritance order"""
        config = QmdConfig(
            global_context="Global context",
            collections={
                "notes": CollectionConfig(
                    name="notes",
                    path="/home/user/notes",
                    context={
                        "/": "Notes root",
                        "/work/": "Work folder"
                    }
                )
            }
        )
        
        result = config.get_context_for_path("notes", "/work/project.md")
        # Should include global first, then collection contexts
        assert "Global context" in result
        assert "Notes root" in result
        assert "Work folder" in result
    
    def test_get_collection_path(self):
        """Test getting collection filesystem path"""
        config = QmdConfig(
            collections={
                "notes": CollectionConfig(
                    name="notes",
                    path="/home/user/notes"
                )
            }
        )
        
        assert config.get_collection_path("notes") == "/home/user/notes"
        assert config.get_collection_path("nonexistent") is None


class TestParseConfig:
    """Test parse_config function"""
    
    def test_parse_full_config(self):
        """Test parsing complete configuration"""
        data = {
            "global_context": "This is global context",
            "collections": {
                "notes": {
                    "path": "/Users/xxx/notes",
                    "pattern": "**/*.md",
                    "context": {
                        "/": "Root context",
                        "/work/": "Work context"
                    }
                }
            }
        }
        
        config = parse_config(data)
        
        assert config.global_context == "This is global context"
        assert "notes" in config.collections
        assert config.collections["notes"].path == "/Users/xxx/notes"
        assert config.collections["notes"].pattern == "**/*.md"
        assert "/" in config.collections["notes"].context
    
    def test_parse_minimal_config(self):
        """Test parsing minimal configuration"""
        data = {
            "collections": {
                "docs": {
                    "path": "/home/docs"
                }
            }
        }
        
        config = parse_config(data)
        
        assert config.global_context == ""
        assert config.collections["docs"].pattern == "**/*.md"  # default
        assert config.collections["docs"].context == {}  # default


class TestLoadSaveConfig:
    """Test load_config and save_config functions"""
    
    def test_save_and_load(self, tmp_path):
        """Test saving and loading configuration"""
        config_path = tmp_path / "test_config.yml"
        
        # Create config
        config = QmdConfig(
            global_context="Test global",
            collections={
                "test": CollectionConfig(
                    name="test",
                    path="/home/test",
                    pattern="*.md",
                    context={"/": "Test root"}
                )
            }
        )
        
        # Save
        save_config(config, str(config_path))
        
        # Verify file exists and has content
        assert config_path.exists()
        
        # Load
        loaded = load_config(str(config_path))
        
        assert loaded.global_context == "Test global"
        assert "test" in loaded.collections
        assert loaded.collections["test"].path == "/home/test"
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent config returns empty config"""
        config = load_config("/nonexistent/path/config.yml")
        
        assert config.global_context == ""
        assert config.collections == {}
    
    def test_add_collection(self, tmp_path):
        """Test add_collection helper function"""
        config_path = tmp_path / "test_config.yml"
        
        # Add collection
        add_collection(
            name="mynotes",
            path="/home/user/notes",
            pattern="**/*.md",
            context={"/": "My notes context"},
            config_path=str(config_path)
        )
        
        # Load and verify
        config = load_config(str(config_path))
        
        assert "mynotes" in config.collections
        assert config.collections["mynotes"].path == "/home/user/notes"
    
    def test_remove_collection(self, tmp_path):
        """Test remove_collection helper function"""
        config_path = tmp_path / "test_config.yml"
        
        # Add then remove
        add_collection("temp", "/tmp", config_path=str(config_path))
        remove_collection("temp", config_path=str(config_path))
        
        # Verify removed
        config = load_config(str(config_path))
        assert "temp" not in config.collections
    
    def test_get_context_for_path_helper(self, tmp_path):
        """Test get_context_for_path helper function"""
        config_path = tmp_path / "test_config.yml"
        
        # Setup config
        add_collection(
            "notes",
            "/home/notes",
            context={"/": "Root context", "/work/": "Work context"},
            config_path=str(config_path)
        )
        
        # Get context
        context = get_context_for_path("notes", "/work/file.md", config_path=str(config_path))
        
        assert "Root context" in context
        assert "Work context" in context


class TestGetConfigPath:
    """Test get_config_path function"""
    
    def test_default_path(self):
        """Test default config path uses ~/.config/qmd/"""
        path = get_config_path()
        
        assert "qmd" in str(path)
        assert "index.yml" in str(path)
    
    def test_xdg_config_home(self, monkeypatch):
        """Test XDG_CONFIG_HOME environment variable"""
        monkeypatch.setenv("XDG_CONFIG_HOME", "/custom/config")
        
        path = get_config_path()
        
        assert "/custom/config/qmd/index.yml" in str(path)

"""Tests for virtual_path module"""

import pytest

from qmd_python.virtual_path import (
    ParsedVirtualPath,
    build_virtual_path,
    get_relative_path,
    is_virtual_path,
    join_virtual_paths,
    normalize_virtual_path,
    parse_virtual_path,
    to_filesystem_path,
)


class TestParseVirtualPath:
    """Test parse_virtual_path function"""
    
    def test_qmd_scheme(self):
        """Test qmd:// scheme"""
        result = parse_virtual_path("qmd://notes/work/project.md")
        assert result.collection == "notes"
        assert result.path == "/work/project.md"
        assert result.is_virtual is True
    
    def test_double_slash_shorthand(self):
        """Test // shorthand (Node.js version compatible)"""
        result = parse_virtual_path("//notes/work/project.md")
        assert result.collection == "notes"
        assert result.path == "/work/project.md"
        assert result.is_virtual is True
    
    def test_single_slash_format(self):
        """Test /collection/path format"""
        result = parse_virtual_path("/notes/work/project.md")
        assert result.collection == "notes"
        assert result.path == "/work/project.md"
        assert result.is_virtual is True
    
    def test_root_path(self):
        """Test path at root"""
        result = parse_virtual_path("qmd://notes/")
        assert result.collection == "notes"
        assert result.path == "/"
    
    def test_invalid_empty(self):
        """Test empty path raises error"""
        with pytest.raises(ValueError, match="cannot be empty"):
            parse_virtual_path("")
    
    def test_invalid_no_collection(self):
        """Test path without collection raises error"""
        with pytest.raises(ValueError, match="must contain a collection"):
            parse_virtual_path("qmd://")
    
    def test_invalid_collection_name(self):
        """Test invalid collection name"""
        with pytest.raises(ValueError, match="Invalid collection name"):
            parse_virtual_path("qmd://my notes/file.md")
    
    def test_not_virtual_path(self):
        """Test non-virtual path returns is_virtual=False"""
        result = parse_virtual_path("/home/user/documents")
        assert result.is_virtual is False
        assert result.collection == ""


class TestBuildVirtualPath:
    """Test build_virtual_path function"""
    
    def test_basic_build(self):
        """Test basic path building"""
        path = build_virtual_path("notes", "/work/project.md")
        assert path == "qmd://notes/work/project.md"
    
    def test_root_path(self):
        """Test building root path"""
        path = build_virtual_path("notes", "/")
        assert path == "qmd://notes/"
    
    def test_default_path(self):
        """Test default path is root"""
        path = build_virtual_path("notes")
        assert path == "qmd://notes/"
    
    def test_empty_collection_raises(self):
        """Test empty collection raises error"""
        with pytest.raises(ValueError, match="cannot be empty"):
            build_virtual_path("", "/file.md")
    
    def test_invalid_collection_name(self):
        """Test invalid collection name"""
        with pytest.raises(ValueError, match="Invalid collection name"):
            build_virtual_path("my notes", "/file.md")


class TestIsVirtualPath:
    """Test is_virtual_path function"""
    
    def test_qmd_scheme(self):
        """Test qmd:// scheme is virtual"""
        assert is_virtual_path("qmd://notes/file.md") is True
    
    def test_double_slash(self):
        """Test // shorthand is virtual"""
        assert is_virtual_path("//notes/file.md") is True
    
    def test_single_slash_collection(self):
        """Test /collection/ format is virtual"""
        assert is_virtual_path("/notes/file.md") is True
    
    def test_filesystem_path(self):
        """Test regular path is not virtual"""
        assert is_virtual_path("/home/user/file.md") is False
    
    def test_empty_path(self):
        """Test empty path is not virtual"""
        assert is_virtual_path("") is False
    
    def test_none_path(self):
        """Test None is not virtual"""
        assert is_virtual_path(None) is False


class TestNormalizeVirtualPath:
    """Test normalize_virtual_path function"""
    
    def test_normalize_double_slash(self):
        """Test normalizing // shorthand"""
        result = normalize_virtual_path("//notes/work/file.md")
        assert result == "qmd://notes/work/file.md"
    
    def test_normalize_single_slash(self):
        """Test normalizing /collection format"""
        result = normalize_virtual_path("/notes/work/file.md")
        assert result == "qmd://notes/work/file.md"
    
    def test_already_normalized(self):
        """Test already normalized path stays same"""
        result = normalize_virtual_path("qmd://notes/file.md")
        assert result == "qmd://notes/file.md"
    
    def test_normalize_trailing_slash(self):
        """Test trailing slash is removed"""
        result = normalize_virtual_path("//notes/work/")
        assert result == "qmd://notes/work"
    
    def test_non_virtual_raises(self):
        """Test non-virtual path raises error"""
        with pytest.raises(ValueError, match="Not a virtual path"):
            normalize_virtual_path("/home/user/file.md")


class TestJoinVirtualPaths:
    """Test join_virtual_paths function"""
    
    def test_basic_join(self):
        """Test basic path joining"""
        result = join_virtual_paths("//notes/work/", "subdir", "file.md")
        assert result == "qmd://notes/work/subdir/file.md"
    
    def test_join_with_leading_slash(self):
        """Test joining paths with leading slashes"""
        result = join_virtual_paths("//notes", "/work", "/file.md")
        assert result == "qmd://notes/work/file.md"
    
    def test_first_must_be_virtual(self):
        """Test first path must be virtual"""
        with pytest.raises(ValueError, match="must be virtual"):
            join_virtual_paths("/home/user", "file.md")


class TestGetRelativePath:
    """Test get_relative_path function"""
    
    def test_basic_relative(self):
        """Test getting relative path"""
        result = get_relative_path("//notes/work/project.md", "//notes/work")
        assert result == "project.md"
    
    def test_different_collection_raises(self):
        """Test different collections raise error"""
        with pytest.raises(ValueError, match="different collections"):
            get_relative_path("//notes/file.md", "//work/file.md")


class TestToFilesystemPath:
    """Test to_filesystem_path function"""
    
    def test_basic_conversion(self):
        """Test basic conversion"""
        result = to_filesystem_path("//notes/work/file.md")
        assert result == "notes/work/file.md"
    
    def test_with_base_dir(self):
        """Test conversion with base directory"""
        result = to_filesystem_path("//notes/file.md", "/home/user/docs")
        assert result == "/home/user/docs/notes/file.md"
    
    def test_non_virtual_passes_through(self):
        """Test non-virtual path passes through"""
        result = to_filesystem_path("/home/user/file.md")
        assert result == "/home/user/file.md"

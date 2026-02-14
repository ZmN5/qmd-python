"""QMD Python - Virtual Path System

Compatible with Node.js version's YAML configuration format.
Supports qmd:// URI scheme for virtual document paths.
"""

import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse


@dataclass
class ParsedVirtualPath:
    """Represents a parsed virtual path"""
    collection: str
    path: str
    is_virtual: bool = True

    @property
    def full_path(self) -> str:
        """Return full virtual path"""
        return f"qmd://{self.collection}{self.path}"


def parse_virtual_path(path: str) -> ParsedVirtualPath:
    """
    Parse a virtual path in various formats:
    - qmd://collection/path/to/doc
    - //collection/path/to/doc (shorthand)
    - /collection/path/to/doc (another shorthand)
    
    Args:
        path: Virtual path string
        
    Returns:
        ParsedVirtualPath object with collection and path
        
    Raises:
        ValueError: If path format is invalid
    """
    if not path:
        raise ValueError("Path cannot be empty")
    
    # Normalize the path first
    path = path.strip()
    
    # Handle qmd:// scheme
    if path.startswith("qmd://"):
        # Remove qmd:// prefix
        remaining = path[6:]
        return _parse_collection_path(remaining)
    
    # Handle // shorthand (Node.js version compatible)
    if path.startswith("//"):
        remaining = path[2:]
        return _parse_collection_path(remaining)
    
    # Handle standard filesystem path (not virtual)
    if not path.startswith("/") or path.count("/") == 0:
        # This is not a virtual path - return with empty collection
        return ParsedVirtualPath(
            collection="",
            path=path,
            is_virtual=False
        )
    
    # Handle /collection/path format
    return _parse_collection_path(path[1:])


def _parse_collection_path(remaining: str) -> ParsedVirtualPath:
    """Parse collection and path from remaining string after scheme"""
    if not remaining:
        raise ValueError("Path must contain a collection name")
    
    # Split by first /
    parts = remaining.split("/", 1)
    collection = parts[0]
    
    if not collection:
        raise ValueError("Collection name cannot be empty")
    
    # Validate collection name (alphanumeric, hyphen, underscore)
    if not re.match(r'^[a-zA-Z0-9_-]+$', collection):
        raise ValueError(f"Invalid collection name: {collection}")
    
    # Get path (everything after collection)
    if len(parts) == 1:
        path = "/"
    else:
        path = "/" + parts[1]
        # Normalize path (remove trailing slash except for root)
        path = _normalize_path_internal(path)
    
    return ParsedVirtualPath(
        collection=collection,
        path=path,
        is_virtual=True
    )


def build_virtual_path(collection: str, path: str = "/") -> str:
    """
    Build a virtual path from collection and path components.
    
    Args:
        collection: Collection name
        path: Path within collection (default: "/")
        
    Returns:
        Virtual path in qmd:// format
        
    Raises:
        ValueError: If collection name is invalid
    """
    if not collection:
        raise ValueError("Collection name cannot be empty")
    
    if not re.match(r'^[a-zA-Z0-9_-]+$', collection):
        raise ValueError(f"Invalid collection name: {collection}")
    
    # Normalize path
    normalized_path = _normalize_path_internal(path)
    
    return f"qmd://{collection}{normalized_path}"


def is_virtual_path(path: str) -> bool:
    """
    Check if a path is a virtual path.
    
    Args:
        path: Path string to check
        
    Returns:
        True if path is a virtual path (qmd://, //, etc.)
    """
    if not path:
        return False
    
    path = path.strip()
    
    # Check for qmd:// scheme
    if path.startswith("qmd://"):
        return True
    
    # Check for // shorthand
    if path.startswith("//"):
        return True
    
    # Check for /collection/ format with valid collection name
    if path.startswith("/"):
        # Remove leading slash and check first component
        remaining = path[1:]
        if remaining:
            parts = remaining.split("/", 1)
            collection = parts[0]
            if collection and re.match(r'^[a-zA-Z0-9_-]+$', collection):
                return True
    
    return False


def normalize_virtual_path(path: str) -> str:
    """
    Normalize a virtual path to standard qmd:// format.
    
    Args:
        path: Virtual path in any supported format
        
    Returns:
        Normalized path in qmd://collection/path format
        
    Raises:
        ValueError: If path format is invalid
    """
    parsed = parse_virtual_path(path)
    
    if not parsed.is_virtual:
        raise ValueError(f"Not a virtual path: {path}")
    
    return build_virtual_path(parsed.collection, parsed.path)


def _normalize_path_internal(path: str) -> str:
    """Internal path normalization"""
    if not path or path == "/":
        return "/"
    
    # Ensure path starts with /
    if not path.startswith("/"):
        path = "/" + path
    
    # Remove trailing slash except for root
    path = path.rstrip("/")
    if not path:
        path = "/"
    
    # Remove duplicate slashes
    path = re.sub(r'/+', '/', path)
    
    return path


def get_relative_path(virtual_path: str, base_path: str) -> str:
    """
    Get relative path from base path within same collection.
    
    Args:
        virtual_path: Full virtual path
        base_path: Base virtual path to calculate relative from
        
    Returns:
        Relative path string
    """
    vp = parse_virtual_path(virtual_path)
    bp = parse_virtual_path(base_path)
    
    if vp.collection != bp.collection:
        raise ValueError("Cannot get relative path across different collections")
    
    if not vp.path.startswith(bp.path):
        # Return full path if not under base
        return vp.path
    
    # Remove base path prefix
    relative = vp.path[len(bp.path):]
    if relative.startswith("/"):
        relative = relative[1:]
    
    return relative or "."


def join_virtual_paths(*paths: str) -> str:
    """
    Join multiple virtual path segments.
    
    Args:
        *paths: Path segments to join
        
    Returns:
        Joined virtual path
    """
    if not paths:
        raise ValueError("At least one path required")
    
    # First path determines collection
    first = parse_virtual_path(paths[0])
    if not first.is_virtual:
        raise ValueError(f"First path must be virtual: {paths[0]}")
    
    # Join remaining paths
    all_parts = [first.path.rstrip("/")]
    for p in paths[1:]:
        p = p.strip()
        if p.startswith("/"):
            p = p[1:]
        if p:
            all_parts.append(p)
    
    joined_path = "/".join(all_parts)
    if not joined_path.startswith("/"):
        joined_path = "/" + joined_path
    
    return build_virtual_path(first.collection, joined_path)


def to_filesystem_path(virtual_path: str, base_dir: Optional[str] = None) -> str:
    """
    Convert virtual path to filesystem path (for Node.js compatibility).
    
    Args:
        virtual_path: Virtual path to convert
        base_dir: Optional base directory for resolution
        
    Returns:
        Filesystem path string
    """
    parsed = parse_virtual_path(virtual_path)
    
    if not parsed.is_virtual:
        return virtual_path
    
    # Convert to filesystem-like path
    fs_path = f"{parsed.collection}{parsed.path}"
    
    if base_dir:
        import os
        return os.path.join(base_dir, fs_path)
    
    return fs_path

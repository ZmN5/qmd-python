"""QMD Python - Collections Configuration

Handles hierarchical context inheritance from YAML configuration files.
Compatible with Node.js version's ~/.config/qmd/index.yml format.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class CollectionConfig:
    """Configuration for a single collection"""
    name: str
    path: str
    pattern: str = "**/*.md"
    context: Dict[str, str] = field(default_factory=dict)
    
    def get_context_for_path(self, doc_path: str) -> str:
        """
        Get applicable context for a document path.
        
        Args:
            doc_path: Path within collection (e.g., "/work/project.md")
            
        Returns:
            Combined context string (global + matching contexts)
        """
        # Normalize path
        doc_path = self._normalize_path(doc_path)
        
        # Find all matching context rules, sorted by prefix length (shortest first)
        matching_contexts = []
        
        for prefix, context_text in self.context.items():
            normalized_prefix = self._normalize_path(prefix)
            
            # Check if document path starts with this prefix
            if doc_path.startswith(normalized_prefix):
                matching_contexts.append((len(normalized_prefix), context_text))
        
        # Sort by prefix length (shortest first for natural inheritance order)
        matching_contexts.sort(key=lambda x: x[0])
        
        # Join all matching contexts
        if matching_contexts:
            return "\n\n".join([ctx for _, ctx in matching_contexts])
        
        return ""
    
    @staticmethod
    def _normalize_path(path: str) -> str:
        """Normalize path for comparison"""
        if not path.startswith("/"):
            path = "/" + path
        # Remove trailing slash except for root
        if path != "/":
            path = path.rstrip("/")
        return path


@dataclass
class QmdConfig:
    """Root QMD configuration"""
    collections: Dict[str, CollectionConfig] = field(default_factory=dict)
    global_context: str = ""
    
    def get_context_for_path(self, collection_name: str, doc_path: str) -> str:
        """
        Get full context for a document path in a collection.
        
        Context inheritance order (shortest to longest prefix):
        1. Global context (always included if set)
        2. Collection-specific contexts matching the path (sorted by prefix length)
        
        Args:
            collection_name: Name of the collection
            doc_path: Path within collection
            
        Returns:
            Combined context string
        """
        contexts = []
        
        # Add global context first
        if self.global_context:
            contexts.append(self.global_context)
        
        # Add collection-specific contexts
        if collection_name in self.collections:
            coll_context = self.collections[collection_name].get_context_for_path(doc_path)
            if coll_context:
                contexts.append(coll_context)
        
        return "\n\n".join(contexts)
    
    def get_collection_path(self, name: str) -> Optional[str]:
        """Get filesystem path for a collection"""
        if name in self.collections:
            return self.collections[name].path
        return None


def get_config_path() -> Path:
    """Get the default configuration file path"""
    config_home = os.environ.get("XDG_CONFIG_HOME")
    if not config_home:
        config_home = Path.home() / ".config"
    else:
        config_home = Path(config_home)
    
    return config_home / "qmd" / "index.yml"


def load_config(config_path: Optional[str] = None) -> QmdConfig:
    """
    Load QMD configuration from YAML file.
    
    Args:
        config_path: Path to config file (default: ~/.config/qmd/index.yml)
        
    Returns:
        QmdConfig object
        
    Example YAML format:
        collections:
          notes:
            path: /Users/xxx/notes
            pattern: "**/*.md"
            context:
              "/": "根上下文"
              "/work/": "工作上下文"
        global_context: "全局上下文"
    """
    if config_path is None:
        config_path = get_config_path()
    else:
        config_path = Path(config_path)
    
    # Return empty config if file doesn't exist
    if not config_path.exists():
        return QmdConfig()
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"Warning: Failed to load config from {config_path}: {e}")
        return QmdConfig()
    
    return parse_config(data)


def parse_config(data: Dict[str, Any]) -> QmdConfig:
    """
    Parse configuration data into QmdConfig object.
    
    Args:
        data: Parsed YAML data
        
    Returns:
        QmdConfig object
    """
    config = QmdConfig()
    
    # Parse global context
    if "global_context" in data:
        config.global_context = str(data["global_context"])
    
    # Parse collections
    if "collections" in data and isinstance(data["collections"], dict):
        for name, coll_data in data["collections"].items():
            if not isinstance(coll_data, dict):
                continue
            
            # Required: path
            if "path" not in coll_data:
                continue
            
            coll_config = CollectionConfig(
                name=name,
                path=coll_data["path"],
                pattern=coll_data.get("pattern", "**/*.md"),
                context={}
            )
            
            # Parse context rules
            if "context" in coll_data and isinstance(coll_data["context"], dict):
                for prefix, context_text in coll_data["context"].items():
                    coll_config.context[prefix] = str(context_text)
            
            config.collections[name] = coll_config
    
    return config


def save_config(config: QmdConfig, config_path: Optional[str] = None):
    """
    Save QMD configuration to YAML file.
    
    Args:
        config: QmdConfig object to save
        config_path: Path to config file (default: ~/.config/qmd/index.yml)
    """
    if config_path is None:
        config_path = get_config_path()
    else:
        config_path = Path(config_path)
    
    # Ensure directory exists
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Build YAML data
    data = {}
    
    if config.global_context:
        data["global_context"] = config.global_context
    
    if config.collections:
        data["collections"] = {}
        for name, coll in config.collections.items():
            coll_data = {
                "path": coll.path,
                "pattern": coll.pattern,
            }
            if coll.context:
                coll_data["context"] = coll.context
            data["collections"][name] = coll_data
    
    # Write YAML
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)


def get_context_for_path(collection: str, path: str, config_path: Optional[str] = None) -> str:
    """
    Convenience function to get context for a path.
    
    Args:
        collection: Collection name
        path: Path within collection
        config_path: Optional custom config path
        
    Returns:
        Combined context string
    """
    config = load_config(config_path)
    return config.get_context_for_path(collection, path)


def add_collection(
    name: str,
    path: str,
    pattern: str = "**/*.md",
    context: Optional[Dict[str, str]] = None,
    config_path: Optional[str] = None
):
    """
    Add or update a collection in the configuration.
    
    Args:
        name: Collection name
        path: Filesystem path
        pattern: File pattern (default: "**/*.md")
        context: Context rules dictionary
        config_path: Optional custom config path
    """
    config = load_config(config_path)
    
    config.collections[name] = CollectionConfig(
        name=name,
        path=path,
        pattern=pattern,
        context=context or {}
    )
    
    save_config(config, config_path)


def remove_collection(name: str, config_path: Optional[str] = None):
    """
    Remove a collection from the configuration.
    
    Args:
        name: Collection name to remove
        config_path: Optional custom config path
    """
    config = load_config(config_path)
    
    if name in config.collections:
        del config.collections[name]
        save_config(config, config_path)

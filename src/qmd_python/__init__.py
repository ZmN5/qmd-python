"""QMD Python - A minimal local document search engine

Enhanced with:
- Structured query types (lex/vec/hyde)
- HyDE support for hypothetical document generation
- Virtual path system compatible with Node.js version
- Hierarchical context inheritance from YAML config
- Token-level chunking with AutoTokenizer
- LLM session management with reference counting
"""

from .collections_config import (
    CollectionConfig,
    QmdConfig,
    add_collection,
    get_config_path,
    get_context_for_path,
    load_config,
    remove_collection,
    save_config,
)
from .embeddings import EmbeddingModel
from .indexer import Indexer
from .llm_session import (
    LLMSessionManager,
    ManagedLLMClient,
    SessionInfo,
    create_transformers_manager,
)
from .query_expansion import (
    ExpandedQuery,
    QueryExpansionResult,
    QueryExpander,
    QueryType,
    RoutingExpander,
    StructuredQuery,
)
from .query_expansion_grammar import (
    GrammarConstrainedExpander,
)
from .reranker import QwenReranker
from .store import Document, SearchResult, Store
from .virtual_path import (
    ParsedVirtualPath,
    build_virtual_path,
    get_relative_path,
    is_virtual_path,
    join_virtual_paths,
    normalize_virtual_path,
    parse_virtual_path,
    to_filesystem_path,
)

__version__ = "0.2.0"

__all__ = [
    # Core classes
    "Store",
    "Document",
    "SearchResult",
    "EmbeddingModel",
    "Indexer",
    "QwenReranker",
    # Query expansion (legacy)
    "QueryExpander",
    "ExpandedQuery",
    "QueryType",
    "StructuredQuery",
    "QueryExpansionResult",
    "RoutingExpander",
    # Query expansion (grammar-constrained)
    "GrammarConstrainedExpander",
    # Virtual path system
    "ParsedVirtualPath",
    "parse_virtual_path",
    "build_virtual_path",
    "is_virtual_path",
    "normalize_virtual_path",
    "get_relative_path",
    "join_virtual_paths",
    "to_filesystem_path",
    # Collections config
    "QmdConfig",
    "CollectionConfig",
    "load_config",
    "save_config",
    "get_config_path",
    "get_context_for_path",
    "add_collection",
    "remove_collection",
    # LLM session management
    "LLMSessionManager",
    "SessionInfo",
    "ManagedLLMClient",
    "create_transformers_manager",
]

"""QMD Python - A minimal local document search engine"""

from .embeddings import EmbeddingModel
from .indexer import Indexer
from .reranker import QwenReranker
from .store import Document, SearchResult, Store

__version__ = "0.1.0"

__all__ = [
    "Store",
    "Document",
    "SearchResult",
    "EmbeddingModel",
    "Indexer",
    "QwenReranker",
]

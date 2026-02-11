"""QMD Python - Embedding module for vector search"""

from typing import List, Optional
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class EmbeddingModel:
    """Wrapper for sentence-transformers embedding model"""
    
    DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
    
    def __init__(self, model_name: Optional[str] = None):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required for embeddings. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model_name = model_name or self.DEFAULT_MODEL
        self.model = SentenceTransformer(self.model_name)
        self.dimensions = self.model.get_sentence_embedding_dimension()
    
    def encode(self, texts: str | List[str]) -> np.ndarray:
        """Encode text(s) to embeddings"""
        if isinstance(texts, str):
            texts = [texts]
        
        # Add prefix for queries (BGE models benefit from this)
        if len(texts) == 1:
            # Check if it looks like a query (short text)
            if len(texts[0]) < 200:
                texts = [f"Represent this sentence for searching relevant passages: {texts[0]}"]
        
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 10
        )
        
        return embeddings
    
    def encode_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode documents in batches"""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True
        )

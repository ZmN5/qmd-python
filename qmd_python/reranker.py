"""QMD Python - Qwen3-Reranker cross-encoder reranking"""

import torch
from typing import List, Tuple, Optional
import warnings


class QwenReranker:
    """Qwen3-Reranker-0.6B cross-encoder for result reranking"""
    
    def __init__(self, model_name: str = "Qwen/Qwen3-Reranker-0.6B", device: Optional[str] = None):
        """
        Initialize the Qwen reranker
        
        Args:
            model_name: HuggingFace model name (default: Qwen/Qwen3-Reranker-0.6B)
            device: Device to run on ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        
        # Lazy loading - model loaded on first use
        self._tokenizer = None
        self._model = None
    
    def _load_model(self):
        """Lazy load model and tokenizer"""
        if self._model is not None:
            return
        
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers library required for reranking. "
                "Install with: pip install transformers torch"
            )
        
        warnings.filterwarnings("ignore", message=".*torch.utils.checkpoint.*")
        
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device if self.device != "mps" else None,
            trust_remote_code=True
        )
        
        if self.device == "mps":
            self._model = self._model.to(self.device)
        
        self._model.eval()
    
    def rerank(self, query: str, documents: List[str], batch_size: int = 8) -> List[Tuple[int, float]]:
        """
        Rerank documents by relevance to query
        
        Args:
            query: Search query
            documents: List of document texts to rerank
            batch_size: Batch size for inference
            
        Returns:
            List of (original_index, score) tuples, sorted by score descending
        """
        if not documents:
            return []
        
        self._load_model()
        
        scores = []
        
        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_indices = list(range(i, min(i + batch_size, len(documents))))
            
            # Tokenize
            inputs = self._tokenizer(
                [query] * len(batch_docs),
                batch_docs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get scores
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits.squeeze(-1)
                batch_scores = torch.sigmoid(logits).cpu().tolist()
            
            # Handle single result (scalar vs list)
            if not isinstance(batch_scores, list):
                batch_scores = [batch_scores]
            
            scores.extend(zip(batch_indices, batch_scores))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores
    
    def compute_scores(self, query: str, documents: List[str], batch_size: int = 8) -> List[float]:
        """
        Compute relevance scores for documents
        
        Args:
            query: Search query
            documents: List of document texts
            batch_size: Batch size for inference
            
        Returns:
            List of scores in same order as documents
        """
        ranked = self.rerank(query, documents, batch_size)
        # Restore original order
        scores = [0.0] * len(documents)
        for idx, score in ranked:
            scores[idx] = score
        return scores


class DummyReranker:
    """Dummy reranker for testing without model download"""
    
    def rerank(self, query: str, documents: List[str], batch_size: int = 8) -> List[Tuple[int, float]]:
        """Return random scores"""
        import random
        scores = [(i, random.random()) for i in range(len(documents))]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores
    
    def compute_scores(self, query: str, documents: List[str], batch_size: int = 8) -> List[float]:
        """Return random scores"""
        import random
        return [random.random() for _ in documents]

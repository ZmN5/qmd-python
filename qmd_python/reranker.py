"""QMD Python - Reranker module using Qwen3-Reranker"""

from typing import List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class QwenReranker:
    """Qwen3-Reranker for cross-encoder document reranking"""
    
    DEFAULT_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"
    
    def __init__(self, model_name: str = None):
        """Initialize the reranker model"""
        self.model_name = model_name or self.DEFAULT_MODEL
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            self.model.eval()
            
            # Use MPS if available (Apple Silicon)
            if torch.backends.mps.is_available():
                self.model = self.model.to("mps")
            elif torch.cuda.is_available():
                self.model = self.model.to("cuda")
                
        except Exception as e:
            raise RuntimeError(f"Failed to load reranker model: {e}")
    
    def rerank(self, query: str, documents: List[str], 
               batch_size: int = 8) -> List[Tuple[int, float]]:
        """
        Rerank documents by relevance to query.
        
        Args:
            query: The search query
            documents: List of document texts to rerank
            batch_size: Batch size for inference
            
        Returns:
            List of (index, score) tuples, sorted by score descending
        """
        if not documents:
            return []
        
        scores = []
        
        with torch.no_grad():
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                
                # Tokenize query-document pairs
                inputs = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )
                
                # Move to device
                if torch.backends.mps.is_available() or torch.cuda.is_available():
                    inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                
                # Get scores
                outputs = self.model(**inputs)
                logits = outputs.logits.squeeze(-1)
                
                # Convert to probability-like scores (sigmoid)
                batch_scores = torch.sigmoid(logits).cpu().numpy()
                scores.extend(batch_scores.tolist() if hasattr(batch_scores, 'tolist') else [batch_scores])
        
        # Create index-score pairs and sort
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        
        return indexed_scores
    
    def rerank_with_position_aware_blend(
        self,
        query: str,
        documents: List[str],
        rrf_results: List[Tuple[int, float]],  # (index, rrf_score)
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Rerank with position-aware blending of RRF and reranker scores.
        
        Top results get more weight from RRF to preserve high-confidence matches.
        """
        if not documents:
            return []
        
        # Get reranker scores
        rerank_scores = self.rerank(query, documents[:top_k])
        
        # Create score maps
        rerank_map = {idx: score for idx, score in rerank_scores}
        rrf_map = {idx: score for idx, score in rrf_results[:top_k]}
        
        # Position-aware blending
        blended = []
        for rank, (doc_idx, rrf_score) in enumerate(rrf_results[:top_k]):
            rerank_score = rerank_map.get(doc_idx, 0.0)
            
            # Weight based on RRF rank
            if rank < 3:
                rrf_weight = 0.75
            elif rank < 10:
                rrf_weight = 0.60
            else:
                rrf_weight = 0.40
            
            # Normalize RRF score (it's already roughly 0-1 from RRF formula)
            normalized_rrf = min(rrf_score, 1.0)
            
            # Blend scores
            blended_score = rrf_weight * normalized_rrf + (1 - rrf_weight) * rerank_score
            blended.append((doc_idx, blended_score))
        
        # Sort by blended score
        blended.sort(key=lambda x: x[1], reverse=True)
        
        return blended

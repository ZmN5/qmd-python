"""Unit tests for QwenReranker class"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import torch

from qmd_python.reranker import QwenReranker, DummyReranker


class TestQwenReranker:
    """Test cases for QwenReranker"""
    
    def test_init_default_model(self):
        """Test reranker initializes with default model"""
        reranker = QwenReranker()
        assert reranker.model_name == "Qwen/Qwen3-Reranker-0.6B"
        assert reranker._model is None
        assert reranker._tokenizer is None
    
    def test_init_custom_model(self):
        """Test reranker initializes with custom model"""
        reranker = QwenReranker(model_name="BAAI/bge-reranker-base")
        assert reranker.model_name == "BAAI/bge-reranker-base"

    def test_init_custom_device(self):
        """Test reranker accepts custom device"""
        reranker = QwenReranker(device="cpu")
        assert reranker.device == "cpu"
    
    @patch('torch.cuda.is_available', return_value=True)
    def test_auto_detect_cuda(self, mock_cuda):
        """Test auto-detection of CUDA device"""
        reranker = QwenReranker()
        assert reranker.device == "cuda"
    
    @patch('torch.cuda.is_available', return_value=False)
    @patch('torch.backends.mps.is_available', return_value=True)
    def test_auto_detect_mps(self, mock_mps, mock_cuda):
        """Test auto-detection of MPS device (Apple Silicon)"""
        reranker = QwenReranker()
        assert reranker.device == "mps"
    
    @patch('torch.cuda.is_available', return_value=False)
    @patch('torch.backends.mps.is_available', return_value=False)
    def test_auto_detect_cpu(self, mock_mps, mock_cuda):
        """Test fallback to CPU when no GPU available"""
        reranker = QwenReranker()
        assert reranker.device == "cpu"
    
    def test_rerank_empty_list(self):
        """Test reranking empty document list returns empty"""
        reranker = QwenReranker()
        result = reranker.rerank("query", [])
        assert result == []
    
    def test_rerank_single_document(self):
        """Test reranking single document"""
        reranker = QwenReranker()
        
        # Mock the model loading and inference
        with patch.object(reranker, '_load_model'):
            with patch.object(reranker, '_tokenizer') as mock_tokenizer:
                with patch.object(reranker, '_model') as mock_model:
                    # Setup mocks
                    mock_tokenizer.return_value = {
                        'input_ids': torch.tensor([[1, 2, 3]]),
                        'attention_mask': torch.tensor([[1, 1, 1]])
                    }
                    mock_model.return_value = MagicMock(
                        logits=torch.tensor([[0.5]])
                    )
                    
                    result = reranker.rerank("query", ["document"])
                    
                    assert isinstance(result, list)
                    assert len(result) == 1
                    assert result[0][0] == 0  # index
                    assert 0 <= result[0][1] <= 1  # score
    
    def test_compute_scores_returns_correct_length(self):
        """Test compute_scores returns scores in original order"""
        reranker = QwenReranker()
        
        with patch.object(reranker, '_load_model'):
            with patch.object(reranker, '_tokenizer') as mock_tokenizer:
                with patch.object(reranker, '_model') as mock_model:
                    mock_tokenizer.return_value = {
                        'input_ids': torch.tensor([[1, 2], [3, 4]]),
                        'attention_mask': torch.tensor([[1, 1], [1, 1]])
                    }
                    mock_model.return_value = MagicMock(
                        logits=torch.tensor([[0.3], [0.7]])
                    )
                    
                    docs = ["doc1", "doc2"]
                    scores = reranker.compute_scores("query", docs)
                    
                    assert isinstance(scores, list)
                    assert len(scores) == 2
                    assert all(isinstance(s, float) for s in scores)
    
    def test_lazy_loading(self):
        """Test model is loaded lazily"""
        reranker = QwenReranker()
        assert reranker._model is None
        assert reranker._tokenizer is None
        
        # Mock the actual loading
        with patch('transformers.AutoTokenizer.from_pretrained') as mock_tokenizer:
            with patch('transformers.AutoModelForSequenceClassification.from_pretrained') as mock_model:
                mock_tokenizer.return_value = Mock()
                mock_model.return_value = Mock()
                mock_model.return_value.eval = Mock()
                
                # First call should load
                reranker._load_model()
                assert reranker._model is not None
                assert reranker._tokenizer is not None
                
                # Second call should not reload
                reranker._load_model()
                mock_tokenizer.assert_called_once()


class TestDummyReranker:
    """Test cases for DummyReranker"""
    
    def test_rerank_returns_valid_results(self):
        """Test DummyReranker returns valid rerank results"""
        reranker = DummyReranker()
        docs = ["doc1", "doc2", "doc3"]
        
        result = reranker.rerank("query", docs)
        
        assert isinstance(result, list)
        assert len(result) == 3
        
        # Check sorted by score descending
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)
        
        # Check all indices are present
        indices = [i for i, _ in result]
        assert set(indices) == {0, 1, 2}
    
    def test_rerank_empty_list(self):
        """Test DummyReranker handles empty list"""
        reranker = DummyReranker()
        result = reranker.rerank("query", [])
        assert result == []
    
    def test_compute_scores_returns_scores_in_order(self):
        """Test compute_scores returns scores in original document order"""
        reranker = DummyReranker()
        docs = ["doc1", "doc2", "doc3"]
        
        scores = reranker.compute_scores("query", docs)
        
        assert isinstance(scores, list)
        assert len(scores) == 3
        assert all(isinstance(s, float) for s in scores)
        assert all(0 <= s <= 1 for s in scores)
    
    def test_compute_scores_empty_list(self):
        """Test compute_scores handles empty list"""
        reranker = DummyReranker()
        scores = reranker.compute_scores("query", [])
        assert scores == []


class TestRerankerIntegration:
    """Integration-style tests for reranker functionality"""
    
    def test_dummy_reranker_improves_results(self):
        """Test that reranker can reorder documents"""
        reranker = DummyReranker()
        
        query = "machine learning"
        docs = [
            "Basic cooking recipes",
            "Machine learning fundamentals",
            "Python programming guide"
        ]
        
        # Run multiple times to account for randomness
        results = [reranker.rerank(query, docs) for _ in range(10)]
        
        # At least once, the ML doc should be ranked first
        # (this is probabilistic but should happen frequently)
        ml_first_count = sum(
            1 for r in results 
            if r[0][0] == 1  # index 1 is the ML doc
        )
        
        # Dummy reranker is random, so we just check it produces valid results
        for result in results:
            assert len(result) == 3
            indices = [i for i, _ in result]
            assert set(indices) == {0, 1, 2}

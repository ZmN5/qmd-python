"""QMD Python - Local LLM Query Expansion

This module provides query expansion using local LLM models (Qwen3),
aligned with the original QMD implementation.
"""

import os
import re
import hashlib
import sqlite3
from pathlib import Path
from typing import List, Optional, Dict
from dataclasses import dataclass
import warnings

warnings.filterwarnings("ignore", message=".*torch.utils.checkpoint.*")


@dataclass
class ExpandedQuery:
    """Represents an expanded query with metadata"""
    text: str
    weight: float = 1.0
    source: str = "original"  # 'original', 'llm'


class LLMCache:
    """
    Persistent cache for LLM responses (query expansion, reranking)
    Stored in SQLite for durability across sessions
    """
    
    DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
    
    def __init__(self, db_path: Optional[str] = None, model_name: str = DEFAULT_MODEL):
        """
        Initialize LLM Cache
        
        Args:
            db_path: Path to SQLite database (default: ~/.cache/qmd/cache.sqlite)
            model_name: Name of the LLM model used for expansion
        """
        if db_path is None:
            cache_dir = Path.home() / ".cache" / "qmd-python"
            cache_dir.mkdir(parents=True, exist_ok=True)
            db_path = str(cache_dir / "llm_cache.sqlite")
        
        self.db_path = db_path
        self.model_name = model_name
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        
        self._init_schema()
    
    def _init_schema(self):
        """Initialize cache schema"""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                model_name TEXT NOT NULL,
                cache_type TEXT NOT NULL DEFAULT 'expansion',
                created_at TEXT NOT NULL,
                expires_at TEXT
            )
        """)
        
        self.db.execute("""
            CREATE INDEX IF NOT EXISTS idx_cache_lookup 
            ON llm_cache(cache_type, model_name, query)
        """)
        
        self.db.commit()
    
    def _make_key(self, query: str, cache_type: str = "expansion") -> str:
        """Generate cache key from query and model"""
        key_data = f"{cache_type}:{self.model_name}:{query}"
        return hashlib.sha256(key_data.encode()).hexdigest()[:32]
    
    def get(self, query: str, cache_type: str = "expansion") -> Optional[str]:
        """
        Get cached response for a query
        
        Returns:
            Cached response string or None if not found/expired
        """
        cache_key = self._make_key(query, cache_type)
        
        cursor = self.db.execute("""
            SELECT response FROM llm_cache 
            WHERE cache_key = ? 
            AND (expires_at IS NULL OR expires_at > datetime('now'))
        """, (cache_key,))
        
        row = cursor.fetchone()
        return row['response'] if row else None
    
    def set(self, query: str, response: str, cache_type: str = "expansion", 
            ttl_hours: Optional[int] = None):
        """
        Cache a response
        
        Args:
            query: Original query string
            response: LLM response to cache
            cache_type: Type of cached operation
            ttl_hours: Time-to-live in hours (None for no expiration)
        """
        cache_key = self._make_key(query, cache_type)
        
        from datetime import datetime, timedelta
        created_at = datetime.now().isoformat()
        
        if ttl_hours:
            expires_at = (datetime.now() + timedelta(hours=ttl_hours)).isoformat()
        else:
            expires_at = None
        
        self.db.execute("""
            INSERT OR REPLACE INTO llm_cache 
            (cache_key, query, response, model_name, cache_type, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (cache_key, query, response, self.model_name, cache_type, created_at, expires_at))
        
        self.db.commit()
    
    def clear_expired(self):
        """Remove expired cache entries"""
        self.db.execute("""
            DELETE FROM llm_cache 
            WHERE expires_at IS NOT NULL AND expires_at < datetime('now')
        """)
        self.db.commit()
    
    def clear_all(self):
        """Clear all cache entries"""
        self.db.execute("DELETE FROM llm_cache")
        self.db.commit()
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        cursor = self.db.execute("""
            SELECT 
                COUNT(*) as total,
                COUNT(CASE WHEN expires_at IS NULL OR expires_at > datetime('now') THEN 1 END) as valid,
                COUNT(CASE WHEN expires_at IS NOT NULL AND expires_at < datetime('now') THEN 1 END) as expired
            FROM llm_cache
        """)
        return dict(cursor.fetchone())
    
    def close(self):
        """Close database connection"""
        self.db.close()


class QueryExpander:
    """
    Query expansion using local LLM model (Qwen3)
    
    Aligned with original QMD implementation:
    - Uses local Qwen3 model for query variation generation
    - Persistent SQLite cache with TTL
    - Original query gets 2x weight
    """
    
    DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
    
    def __init__(self, model_name: str = DEFAULT_MODEL,
                 device: Optional[str] = None, use_cache: bool = True,
                 cache_path: Optional[str] = None):
        """
        Initialize query expander
        
        Args:
            model_name: HuggingFace model name (default: Qwen/Qwen3-1.7B)
            device: Device to run on ('cuda', 'cpu', or None for auto)
            use_cache: Whether to use persistent cache
            cache_path: Path to cache database
        """
        self.model_name = model_name
        
        # Auto-detect device
        if device is None:
            try:
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
                elif torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        
        # Cache
        self.use_cache = use_cache
        self.cache = LLMCache(cache_path, model_name) if use_cache else None
        
        # Lazy loading
        self._tokenizer = None
        self._model = None
        self._is_loaded = False
        
        # Memory cache for this session
        self._memory_cache: Dict[str, List[ExpandedQuery]] = {}
    
    def _load_model(self):
        """Lazy load model and tokenizer"""
        if self._is_loaded:
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers library required for LLM query expansion. "
                "Install with: pip install transformers torch"
            )
        
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        # Load model with appropriate settings
        load_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": "auto",
        }
        
        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **load_kwargs
        )
        
        if self.device != "cuda":
            self._model = self._model.to(self.device)
        
        self._model.eval()
        self._is_loaded = True
    
    def expand(self, query: str, num_variations: int = 2) -> List[ExpandedQuery]:
        """
        Expand a query into multiple variations using local LLM
        
        Args:
            query: Original query string
            num_variations: Number of variations to generate (excluding original)
            
        Returns:
            List of ExpandedQuery objects, original query first with 2x weight
        """
        # Check memory cache first
        cache_key = f"{query}:{num_variations}:{self.model_name}"
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]
        
        # Original query with 2x weight
        result = [ExpandedQuery(query, weight=2.0, source="original")]
        
        # Check persistent cache
        if self.cache:
            cached = self.cache.get(query, "expansion")
            if cached:
                variations = self._parse_response(cached, query, num_variations)
                result.extend(variations)
                self._memory_cache[cache_key] = result
                return result
        
        # Load model and generate
        self._load_model()
        
        prompt = self._build_prompt(query, num_variations)
        response = self._generate(prompt)
        
        # Cache response
        if self.cache:
            self.cache.set(query, response, "expansion", ttl_hours=24)
        
        # Parse and return
        variations = self._parse_response(response, query, num_variations)
        result.extend(variations)
        
        # Cache in memory
        self._memory_cache[cache_key] = result
        
        return result
    
    def _build_prompt(self, query: str, num_variations: int) -> str:
        """Build prompt for query expansion"""
        return f"""Generate {num_variations} alternative ways to search for the same information.
The alternatives should be semantically similar but use different words or phrasings.

Original query: "{query}"

Provide only the alternative queries, one per line, without numbering or quotes:"""
    
    def _generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> str:
        """Generate text using the local model"""
        import torch
        
        # Tokenize
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part (after the prompt)
        response = generated_text[len(prompt):].strip()
        
        return response
    
    def _parse_response(self, response: str, original_query: str, num_variations: int) -> List[ExpandedQuery]:
        """Parse LLM response into ExpandedQuery objects"""
        variations = []
        
        # Split by lines and clean
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        
        for line in lines[:num_variations]:
            # Remove list numbering (1., 2., -, etc.)
            import re
            text = re.sub(r'^\d+[.\)]\s*', '', line)  # Remove "1. " or "2) "
            text = re.sub(r'^[-*]\s*', '', text)      # Remove "- " or "* "
            text = text.strip('"\'').strip()
            
            # Skip empty lines and exact duplicates
            if not text or text.lower() == original_query.lower():
                continue
            
            # Skip lines that look like instructions or are too short
            if text.lower().startswith(('generate', 'provide', 'original', 'alternative', 'here')):
                continue
            if len(text) < 3:  # Too short to be a valid query
                continue
            
            variations.append(ExpandedQuery(text, weight=1.0, source="llm"))
        
        return variations
    
    def clear_cache(self):
        """Clear all caches"""
        self._memory_cache.clear()
        if self.cache:
            self.cache.clear_all()
    
    def get_cache_stats(self) -> Optional[Dict]:
        """Get cache statistics"""
        return self.cache.get_stats() if self.cache else None

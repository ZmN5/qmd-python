"""QMD Python - Local LLM Query Expansion with Structured Query Types

This module provides query expansion using local LLM models (Qwen3),
aligned with the original QMD implementation.

New features:
- Structured query types (lex/vec/hyde) with Pydantic validation
- HyDE (Hypothetical Document Embedding) support
- Grammar-constrained output simulation using regex
"""

import hashlib
import re
import sqlite3
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field, validator

warnings.filterwarnings("ignore", message=".*torch.utils.checkpoint.*")


class QueryType(str, Enum):
    """Structured query types for different retrieval methods"""
    LEX = "lex"      # Lexical/BM25 search
    VEC = "vec"      # Vector/semantic search
    HYDE = "hyde"    # Hypothetical Document Embedding


class StructuredQuery(BaseModel):
    """Represents a structured query with type annotation"""
    type: QueryType = Field(..., description="Query type: lex, vec, or hyde")
    content: str = Field(..., description="The query content")
    weight: float = Field(default=1.0, ge=0.0, le=10.0, description="Query weight")
    
    @validator("content")
    def content_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Query content cannot be empty")
        return v.strip()
    
    class Config:
        use_enum_values = True


class QueryExpansionResult(BaseModel):
    """Result of query expansion with multiple query types"""
    original: str = Field(..., description="Original query")
    queries: List[StructuredQuery] = Field(default_factory=list, description="Expanded queries")
    
    def get_by_type(self, query_type: QueryType) -> Optional[StructuredQuery]:
        """Get query by type"""
        for q in self.queries:
            if q.type == query_type:
                return q
        return None
    
    def get_lex_queries(self) -> List[StructuredQuery]:
        """Get all lexical queries"""
        return [q for q in self.queries if q.type == QueryType.LEX]
    
    def get_vec_queries(self) -> List[StructuredQuery]:
        """Get all vector queries (vec + hyde)"""
        return [q for q in self.queries if q.type in (QueryType.VEC, QueryType.HYDE)]


@dataclass
class ExpandedQuery:
    """Represents an expanded query with metadata (legacy compatibility)"""
    text: str
    weight: float = 1.0
    source: str = "original"  # 'original', 'llm', 'hyde'
    query_type: QueryType = field(default=QueryType.VEC)


class LLMCache:
    """
    Persistent cache for LLM responses (query expansion, reranking, hyde)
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

        cursor = self.db.execute(
            """
            SELECT response FROM llm_cache 
            WHERE cache_key = ? 
            AND (expires_at IS NULL OR expires_at > datetime('now'))
        """,
            (cache_key,),
        )

        row = cursor.fetchone()
        return row["response"] if row else None

    def set(
        self,
        query: str,
        response: str,
        cache_type: str = "expansion",
        ttl_hours: int | None = None,
    ):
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

        self.db.execute(
            """
            INSERT OR REPLACE INTO llm_cache 
            (cache_key, query, response, model_name, cache_type, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (cache_key, query, response, self.model_name, cache_type, created_at, expires_at),
        )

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

    def get_stats(self) -> dict:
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
    
    New features:
    - Structured query types (lex/vec/hyde)
    - Grammar-constrained output simulation
    - HyDE support for hypothetical document generation
    """

    DEFAULT_MODEL = "Qwen/Qwen3-1.7B"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        use_cache: bool = True,
        cache_path: Optional[str] = None,
        enable_structured: bool = True,
        enable_hyde: bool = True,
    ):
        """
        Initialize query expander

        Args:
            model_name: HuggingFace model name (default: Qwen/Qwen3-1.7B)
            device: Device to run on ('cuda', 'cpu', or None for auto)
            use_cache: Whether to use persistent cache
            cache_path: Path to cache database
            enable_structured: Enable structured query type generation
            enable_hyde: Enable HyDE (Hypothetical Document Embedding)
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

        # Feature flags
        self.enable_structured = enable_structured
        self.enable_hyde = enable_hyde

        # Lazy loading
        self._tokenizer = None
        self._model = None
        self._is_loaded = False

        # Memory cache for this session
        self._memory_cache: dict[str, list[ExpandedQuery]] = {}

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
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

        # Load model with appropriate settings
        load_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": "auto",
        }

        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"

        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)

        if self.device != "cuda":
            self._model = self._model.to(self.device)

        self._model.eval()
        self._is_loaded = True

    def expand_structured(self, query: str) -> QueryExpansionResult:
        """
        Expand query into structured types (lex/vec/hyde).
        
        Returns a structured result with different query variations optimized
        for different retrieval methods.
        
        Args:
            query: Original query string
            
        Returns:
            QueryExpansionResult with structured queries
        """
        result = QueryExpansionResult(original=query)
        
        # Check cache
        cache_key = f"structured:{query}:{self.model_name}"
        
        if self.cache:
            cached = self.cache.get(query, "structured_expansion")
            if cached:
                queries = self._parse_structured_response(cached)
                result.queries = queries
                return result
        
        # Generate structured queries
        if not self._is_loaded:
            self._load_model()
        
        prompt = self._build_structured_prompt(query)
        response = self._generate(prompt, max_new_tokens=200, temperature=0.5)
        
        # Cache response
        if self.cache:
            self.cache.set(query, response, "structured_expansion", ttl_hours=24)
        
        # Parse structured response
        queries = self._parse_structured_response(response)
        result.queries = queries
        
        return result
    
    def _build_structured_prompt(self, query: str) -> str:
        """Build prompt for structured query expansion"""
        return f"""Generate three query variations for: "{query}"

Each line must follow the format: type: content

Types:
- lex: Optimized for lexical/BM25 search (extract keywords, remove filler words)
- vec: Optimized for semantic/vector search (natural language, preserve meaning)
- hyde: Hypothetical document that would answer this query (declarative answer form)

Requirements:
- lex: Focus on key terms and concepts only
- vec: Rephrase as a natural question or statement
- hyde: Write as if answering the query in 1-2 sentences

Output format (exactly 3 lines):
lex: <keyword-optimized query>
vec: <semantic-friendly query>
hyde: <hypothetical answer document>

Response:"""

    def _parse_structured_response(self, response: str) -> List[StructuredQuery]:
        """
        Parse LLM response into structured queries.
        Uses regex to simulate grammar constraints.
        """
        queries = []
        found_types = set()
        
        # Pattern for type: content format
        pattern = r'^(lex|vec|hyde):\s*(.+?)$'
        
        for line in response.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                type_str = match.group(1).lower()
                content = match.group(2).strip()
                
                # Remove quotes if present
                content = content.strip('"\'')
                
                # Skip if content is empty or too short
                if len(content) < 2:
                    continue
                
                # Skip if already have this type
                if type_str in found_types:
                    continue
                
                try:
                    query_type = QueryType(type_str)
                    queries.append(StructuredQuery(
                        type=query_type,
                        content=content,
                        weight=1.0
                    ))
                    found_types.add(type_str)
                except ValueError:
                    continue
        
        # Fallback: if parsing fails, create default queries
        if len(queries) < 3:
            queries = self._create_fallback_structured_queries(response)
        
        return queries
    
    def _create_fallback_structured_queries(self, original_query: str) -> List[StructuredQuery]:
        """Create fallback structured queries when parsing fails"""
        # Extract just the query part if response contains it
        query = original_query
        if ':' in original_query:
            # Try to extract query from malformed response
            parts = original_query.split('\n')
            for part in parts:
                if ':' in part and len(part) > 10:
                    query = part.split(':', 1)[1].strip()
                    break
        
        return [
            StructuredQuery(
                type=QueryType.LEX,
                content=query,
                weight=1.0
            ),
            StructuredQuery(
                type=QueryType.VEC,
                content=query,
                weight=1.0
            ),
            StructuredQuery(
                type=QueryType.HYDE,
                content=f"Information about {query}",
                weight=1.0
            )
        ]

    def generate_hyde(self, query: str) -> str:
        """
        Generate a hypothetical document for HyDE retrieval.
        
        HyDE converts the query into a declarative answer form,
        which can improve retrieval by matching answer-like documents.
        
        Args:
            query: User query
            
        Returns:
            Hypothetical document text
        """
        # Check cache
        if self.cache:
            cached = self.cache.get(query, "hyde")
            if cached:
                return cached
        
        if not self._is_loaded:
            self._load_model()
        
        prompt = self._build_hyde_prompt(query)
        response = self._generate(prompt, max_new_tokens=150, temperature=0.7)
        
        # Clean up response
        hyde_doc = self._clean_hyde_response(response)
        
        # Cache
        if self.cache:
            self.cache.set(query, hyde_doc, "hyde", ttl_hours=24)
        
        return hyde_doc
    
    def _build_hyde_prompt(self, query: str) -> str:
        """Build prompt for HyDE generation"""
        return f"""Given the query: "{query}"

Write a brief passage (2-3 sentences) that would directly answer or address this query.
Write as if explaining the answer to someone, not as a search query.
Be factual and informative.

Answer passage:"""

    def _clean_hyde_response(self, response: str) -> str:
        """Clean up HyDE response"""
        # Remove common prefixes
        prefixes = [
            "answer:", "passage:", "answer passage:",
            "the answer is", "here is", "this passage"
        ]
        
        cleaned = response.strip()
        for prefix in prefixes:
            if cleaned.lower().startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        
        # Remove quotes
        cleaned = cleaned.strip('"\'')
        
        return cleaned

    def expand(self, query: str, num_variations: int = 2) -> list[ExpandedQuery]:
        """
        Expand a query into multiple variations using local LLM.
        
        This is the legacy method for backward compatibility.
        For structured expansion, use expand_structured().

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
        result = [ExpandedQuery(query, weight=2.0, source="original", query_type=QueryType.VEC)]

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
    
    def expand_with_structured_types(
        self, 
        query: str, 
        include_variations: bool = True
    ) -> List[ExpandedQuery]:
        """
        Expand query with structured types and optional variations.
        
        Returns queries appropriate for different retrieval methods:
        - LEX queries -> Use with FTS/BM25
        - VEC queries -> Use with vector/semantic search
        - HYDE queries -> Use with vector search (treat as pseudo-document)
        
        Args:
            query: Original query
            include_variations: Whether to include LLM variations
            
        Returns:
            List of ExpandedQuery objects with type annotations
        """
        results = []
        
        # Get structured expansion
        structured = self.expand_structured(query)
        
        # Add structured queries
        for sq in structured.queries:
            results.append(ExpandedQuery(
                text=sq.content,
                weight=sq.weight,
                source="structured",
                query_type=sq.type
            ))
        
        # Add variations if requested
        if include_variations:
            variations = self.expand(query, num_variations=2)
            # Skip the original (first item)
            for v in variations[1:]:
                results.append(ExpandedQuery(
                    text=v.text,
                    weight=v.weight,
                    source=v.source,
                    query_type=QueryType.VEC
                ))
        
        return results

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
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the generated part (after the prompt)
        response = generated_text[len(prompt):].strip()

        return response

    def _parse_response(
        self, response: str, original_query: str, num_variations: int
    ) -> list[ExpandedQuery]:
        """Parse LLM response into ExpandedQuery objects"""
        variations = []

        # Split by lines and clean
        lines = [line.strip() for line in response.split("\n") if line.strip()]

        for line in lines[:num_variations]:
            # Remove list numbering (1., 2., -, etc.)

            text = re.sub(r"^\d+[.\)]\s*", "", line)  # Remove "1. " or "2) "
            text = re.sub(r"^[-*]\s*", "", text)  # Remove "- " or "* "
            text = text.strip("\"'").strip()

            # Skip empty lines and exact duplicates
            if not text or text.lower() == original_query.lower():
                continue

            # Skip lines that look like instructions or are too short
            if text.lower().startswith(("generate", "provide", "original", "alternative", "here")):
                continue
            if len(text) < 3:  # Too short to be a valid query
                continue

            variations.append(ExpandedQuery(text, weight=1.0, source="llm", query_type=QueryType.VEC))

        return variations

    def clear_cache(self):
        """Clear all caches"""
        self._memory_cache.clear()
        if self.cache:
            self.cache.clear_all()

    def get_cache_stats(self) -> dict | None:
        """Get cache statistics"""
        return self.cache.get_stats() if self.cache else None


class RoutingExpander:
    """
    High-level expander with built-in routing logic.
    
    Automatically routes queries to appropriate retrieval methods:
    - lex queries -> FTS/BM25
    - vec/hyde queries -> Vector search
    """
    
    def __init__(self, base_expander: Optional[QueryExpander] = None):
        self.expander = base_expander or QueryExpander()
    
    def route_and_expand(self, query: str) -> Dict[QueryType, List[ExpandedQuery]]:
        """
        Expand and route query to appropriate retrieval methods.
        
        Returns:
            Dictionary mapping query types to query lists
        """
        expanded = self.expander.expand_with_structured_types(query, include_variations=True)
        
        # Group by routing target
        routed = {
            QueryType.LEX: [],
            QueryType.VEC: [],
            QueryType.HYDE: []
        }
        
        for eq in expanded:
            if eq.query_type in routed:
                routed[eq.query_type].append(eq)
        
        return routed
    
    def get_fts_queries(self, query: str) -> List[str]:
        """Get queries suitable for FTS/BM25 search"""
        routed = self.route_and_expand(query)
        # Include both lex and vec queries for FTS
        queries = routed[QueryType.LEX] + routed[QueryType.VEC]
        return [eq.text for eq in queries]
    
    def get_vector_queries(self, query: str) -> List[ExpandedQuery]:
        """Get queries suitable for vector search (including HyDE)"""
        routed = self.route_and_expand(query)
        # Include vec and hyde queries
        return routed[QueryType.VEC] + routed[QueryType.HYDE]

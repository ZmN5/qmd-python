"""QMD Python - Grammar-constrained Query Expansion using Outlines

This module provides TRUE Grammar-constrained query expansion using the outlines library,
matching the original QMD (Node) implementation with node-llama-cpp grammar.
"""

import hashlib
import re
import sqlite3
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field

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


class QueryExpansionResult(BaseModel):
    """Result of query expansion with multiple query types"""
    original: str = Field(..., description="Original query")
    queries: List[StructuredQuery] = Field(default_factory=list, description="Expanded queries")
    
    def get_by_type(self, query_type: QueryType) -> Optional[StructuredQuery]:
        for q in self.queries:
            if q.type == query_type:
                return q
        return None


@dataclass
class ExpandedQuery:
    """Represents an expanded query with metadata"""
    text: str
    weight: float = 1.0
    source: str = "original"
    query_type: QueryType = field(default=QueryType.VEC)


class GrammarConstrainedExpander:
    """
    Query expander with TRUE Grammar constraint using outlines library.
    
    This matches the Node.js implementation which uses llama.cpp grammar:
    ```
    root ::= line+
    line ::= type ": " content "\\n"
    type ::= "lex" | "vec" | "hyde"
    content ::= [^\\n]+
    ```
    """

    DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
    
    # Regex pattern that matches the exact grammar:
    # Must produce: type: content\n (exactly 3 lines)
    # Using ^ and $ to ensure exact match of 3 lines
    GRAMMAR_PATTERN = r"^(lex|vec|hyde): ([^\n]+)\n(lex|vec|hyde): ([^\n]+)\n(lex|vec|hyde): ([^\n]+)$"
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        use_cache: bool = True,
        cache_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.use_cache = use_cache
        
        # Device detection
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
        
        # Cache setup
        if cache_path is None:
            cache_dir = Path.home() / ".cache" / "qmd-python"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = str(cache_dir / "grammar_cache.sqlite")
        self.cache_path = cache_path
        
        # Lazy loading
        self._tokenizer = None
        self._model = None
        self._outlines_model = None
        self._is_loaded = False
        self._memory_cache: dict = {}

    def _init_cache(self):
        """Initialize SQLite cache"""
        db = sqlite3.connect(self.cache_path)
        db.execute("""
            CREATE TABLE IF NOT EXISTS grammar_cache (
                cache_key TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                lex TEXT,
                vec TEXT,
                hyde TEXT,
                created_at TEXT NOT NULL
            )
        """)
        db.commit()
        db.close()

    def _load_model(self):
        """Lazy load model with outlines wrapper"""
        if self._is_loaded:
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import outlines
        except ImportError as e:
            raise ImportError(
                f"Required libraries not installed: {e}. "
                "Install with: pip install transformers torch outlines"
            )
        
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, 
            trust_remote_code=True
        )
        
        # Load model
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
        
        # Wrap with outlines for grammar-constrained generation
        self._outlines_model = outlines.models.Transformers(
            self._model, 
            self._tokenizer
        )
        
        self._is_loaded = True
        self._init_cache()

    def expand_structured(self, query: str) -> QueryExpansionResult:
        """
        Expand query using TRUE Grammar constraint.
        
        Uses outlines with regex pattern to force exact format:
        lex: <content>\nvec: <content>\nhyde: <content>
        """
        result = QueryExpansionResult(original=query)
        
        # Check cache
        cache_key = hashlib.sha256(f"grammar:{query}:{self.model_name}".encode()).hexdigest()
        if self.use_cache:
            cached = self._get_cache(cache_key)
            if cached:
                result.queries = cached
                return result
        
        # Generate with grammar constraint
        if not self._is_loaded:
            self._load_model()
        
        import outlines.generate as generate
        
        # Build constrained generator
        generator = generate.regex(self._outlines_model, self.GRAMMAR_PATTERN)
        
        prompt = self._build_grammar_prompt(query)
        
        # Generate with grammar constraint
        # outlines will ONLY produce tokens that match the regex
        response = generator(
            prompt,
            max_tokens=200,
            temperature=0.7,
            top_k=20,
            top_p=0.8,
        )
        
        # Parse the guaranteed-format response
        queries = self._parse_grammar_output(response)
        result.queries = queries
        
        # Cache
        if self.use_cache:
            self._set_cache(cache_key, query, queries)
        
        return result

    def _build_grammar_prompt(self, query: str) -> str:
        """Build prompt for grammar-constrained generation"""
        return f"""Generate exactly three query variations for: "{query}"

Types:
- lex: Keywords for BM25 search (extract key terms only)
- vec: Natural language for vector search  
- hyde: Hypothetical document answering the query

Output MUST follow this exact format (one per line):
lex: <keyword query>
vec: <semantic query>
hyde: <hypothetical answer>

Response:
"""

    def _parse_grammar_output(self, response: str) -> List[StructuredQuery]:
        """Parse guaranteed-format grammar output"""
        queries = []
        
        # Grammar ensures format: type: content\ntype: content\ntype: content
        # But order may vary, so we parse by line
        pattern = r'^(lex|vec|hyde):\s*(.+)$'
        found = {}
        
        for line in response.strip().split('\n'):
            line = line.strip()
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                type_str = match.group(1).lower()
                content = match.group(2).strip().strip('"\'')
                if type_str not in found and len(content) > 1:
                    found[type_str] = content
        
        # Build structured queries in fixed order
        for type_name in ['lex', 'vec', 'hyde']:
            if type_name in found:
                queries.append(StructuredQuery(
                    type=QueryType(type_name),
                    content=found[type_name],
                    weight=1.0
                ))
        
        return queries

    def _get_cache(self, cache_key: str) -> Optional[List[StructuredQuery]]:
        """Get from SQLite cache"""
        try:
            db = sqlite3.connect(self.cache_path)
            cursor = db.execute(
                "SELECT lex, vec, hyde FROM grammar_cache WHERE cache_key = ?",
                (cache_key,)
            )
            row = cursor.fetchone()
            db.close()
            
            if row:
                queries = []
                for type_name, content in zip(['lex', 'vec', 'hyde'], row):
                    if content:
                        queries.append(StructuredQuery(
                            type=QueryType(type_name),
                            content=content,
                            weight=1.0
                        ))
                return queries
        except Exception:
            pass
        return None

    def _set_cache(self, cache_key: str, query: str, queries: List[StructuredQuery]):
        """Save to SQLite cache"""
        try:
            from datetime import datetime
            
            # Build content dict
            content_dict = {q.type.value: q.content for q in queries}
            
            db = sqlite3.connect(self.cache_path)
            db.execute(
                """INSERT OR REPLACE INTO grammar_cache 
                   (cache_key, query, lex, vec, hyde, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    cache_key,
                    query,
                    content_dict.get('lex', ''),
                    content_dict.get('vec', ''),
                    content_dict.get('hyde', ''),
                    datetime.now().isoformat()
                )
            )
            db.commit()
            db.close()
        except Exception:
            pass

    def expand_with_fallback(self, query: str) -> QueryExpansionResult:
        """
        Expand with Grammar constraint, fallback to regex if outlines fails.
        """
        try:
            return self.expand_structured(query)
        except Exception as e:
            # Fallback: use regex-based parser from original implementation
            warnings.warn(f"Grammar constraint failed: {e}, using fallback")
            return self._fallback_expand(query)
    
    def _fallback_expand(self, query: str) -> QueryExpansionResult:
        """Fallback expansion using standard generation + regex parsing"""
        result = QueryExpansionResult(original=query)
        
        if not self._is_loaded:
            self._load_model()
        
        # Standard generation without grammar
        prompt = self._build_grammar_prompt(query)
        
        import torch
        inputs = self._tokenizer(prompt, return_tensors="pt", max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        
        response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response[len(prompt):].strip()
        
        # Parse with regex (original method)
        result.queries = self._parse_grammar_output(response)
        
        return result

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


# Backward compatibility alias
QueryExpander = GrammarConstrainedExpander

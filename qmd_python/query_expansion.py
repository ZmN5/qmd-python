"""QMD Python - Query Expansion for multi-query retrieval"""

import re
from typing import List, Optional, Dict
from dataclasses import dataclass


@dataclass
class ExpandedQuery:
    """Represents an expanded query with metadata"""
    text: str
    weight: float = 1.0
    source: str = "original"  # 'original', 'expansion', 'synonym'


class QueryExpander:
    """
    Query expansion for improving retrieval recall.
    
    Supports multiple strategies:
    - Simple: Synonym-based expansion using wordnet/llm
    - LLM: Use language model to generate variations
    - Hybrid: Combine multiple strategies
    """
    
    def __init__(self, strategy: str = "simple", llm_client=None):
        """
        Initialize query expander
        
        Args:
            strategy: Expansion strategy ('simple', 'llm', 'hybrid')
            llm_client: Optional LLM client for expansion (e.g., OpenAI, Anthropic)
        """
        self.strategy = strategy
        self.llm_client = llm_client
        self._cache: Dict[str, List[ExpandedQuery]] = {}
    
    def expand(self, query: str, num_variations: int = 2) -> List[ExpandedQuery]:
        """
        Expand a query into multiple variations
        
        Args:
            query: Original query string
            num_variations: Number of variations to generate (excluding original)
            
        Returns:
            List of ExpandedQuery objects, original query first with 2x weight
        """
        # Check cache
        cache_key = f"{query}:{num_variations}:{self.strategy}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # Original query with 2x weight
        queries = [ExpandedQuery(query, weight=2.0, source="original")]
        
        if self.strategy == "simple":
            variations = self._simple_expand(query, num_variations)
        elif self.strategy == "llm" and self.llm_client:
            variations = self._llm_expand(query, num_variations)
        elif self.strategy == "hybrid":
            variations = self._hybrid_expand(query, num_variations)
        else:
            variations = self._simple_expand(query, num_variations)
        
        queries.extend(variations)
        
        # Cache result
        self._cache[cache_key] = queries
        
        return queries
    
    def _simple_expand(self, query: str, num_variations: int) -> List[ExpandedQuery]:
        """
        Simple rule-based query expansion using common synonyms and patterns
        """
        variations = []
        query_lower = query.lower()
        
        # Define common synonym mappings for retrieval
        synonyms = {
            # Technical terms
            "authentication": ["login", "sign in", "auth"],
            "authorization": ["permissions", "access control"],
            "deployment": ["deploy", "release", "publish"],
            "configuration": ["config", "settings", "setup"],
            "implementation": ["implement", "code", "develop"],
            "documentation": ["docs", "guide", "manual"],
            "troubleshooting": ["debug", "fix", "error solving"],
            "architecture": ["design", "structure", "system"],
            "performance": ["speed", "optimization", "efficiency"],
            "security": ["protection", "safety", "secure"],
            
            # Business terms
            "revenue": ["income", "sales", "earnings"],
            "strategy": ["plan", "approach", "method"],
            "analysis": ["examine", "evaluate", "assess"],
            "management": ["administration", "control", "oversight"],
            
            # Common actions
            "create": ["make", "build", "generate"],
            "delete": ["remove", "erase", "eliminate"],
            "update": ["modify", "change", "edit"],
            "retrieve": ["fetch", "get", "obtain"],
        }
        
        # Find matching synonyms in query
        for term, alternates in synonyms.items():
            if term in query_lower or any(alt in query_lower for alt in alternates):
                for alt in alternates[:num_variations]:
                    if alt not in query_lower:
                        # Create variation by replacing the term
                        pattern = re.compile(r'\b' + re.escape(term) + r'\b', re.IGNORECASE)
                        variant = pattern.sub(alt, query)
                        if variant != query and len(variations) < num_variations:
                            variations.append(ExpandedQuery(variant, weight=1.0, source="synonym"))
                break  # Only use first match to avoid over-expansion
        
        # If no synonyms found, try word reordering for short queries
        if len(variations) < num_variations and len(query.split()) <= 5:
            words = query.split()
            if len(words) >= 2:
                # Try swapping first two words
                swapped = " ".join([words[1], words[0]] + words[2:])
                if swapped != query:
                    variations.append(ExpandedQuery(swapped, weight=0.8, source="reorder"))
        
        # Fill remaining slots with query + common modifiers
        modifiers = ["guide", "tutorial", "how to", "best practices", "overview"]
        for modifier in modifiers:
            if len(variations) >= num_variations:
                break
            variant = f"{query} {modifier}" if not query.endswith(modifier) else query
            if not any(v.text == variant for v in variations):
                variations.append(ExpandedQuery(variant, weight=0.9, source="modifier"))
        
        return variations[:num_variations]
    
    def _llm_expand(self, query: str, num_variations: int) -> List[ExpandedQuery]:
        """
        Use LLM to generate query variations
        
        Requires llm_client to be set (e.g., OpenAI, Anthropic, or local model)
        """
        if not self.llm_client:
            return self._simple_expand(query, num_variations)
        
        prompt = f"""Generate {num_variations} alternative ways to search for the same information.
The alternatives should be semantically similar but use different words or phrasings.

Original query: "{query}"

Provide only the alternative queries, one per line, without numbering or quotes:"""
        
        try:
            response = self.llm_client.complete(prompt)
            lines = [line.strip() for line in response.split('\n') if line.strip()]
            
            variations = []
            for line in lines[:num_variations]:
                # Clean up the response
                text = line.strip('"\'- ')
                if text and text.lower() != query.lower():
                    variations.append(ExpandedQuery(text, weight=1.0, source="llm"))
            
            return variations
        except Exception as e:
            # Fallback to simple expansion
            return self._simple_expand(query, num_variations)
    
    def _hybrid_expand(self, query: str, num_variations: int) -> List[ExpandedQuery]:
        """
        Combine simple and LLM-based expansion
        """
        # Get simple variations
        simple = self._simple_expand(query, num_variations)
        
        # Get LLM variations if available
        if self.llm_client:
            llm = self._llm_expand(query, num_variations)
            # Merge and deduplicate
            seen = {v.text.lower() for v in simple}
            for v in llm:
                if v.text.lower() not in seen and len(simple) < num_variations:
                    simple.append(v)
        
        return simple[:num_variations]
    
    def clear_cache(self):
        """Clear the expansion cache"""
        self._cache.clear()


class DummyLLMClient:
    """Dummy LLM client for testing without API keys"""
    
    def complete(self, prompt: str) -> str:
        """Return mock expansions based on query content"""
        # Extract query from prompt
        lines = prompt.split('\n')
        query = ""
        for line in lines:
            if line.startswith("Original query:"):
                query = line.split('"')[1] if '"' in line else ""
                break
        
        # Generate simple variations
        words = query.split()
        variations = []
        
        if len(words) >= 2:
            # Word reordering
            variations.append(" ".join([words[1], words[0]] + words[2:]))
        
        # Add common suffixes
        suffixes = ["how to", "tutorial", "guide"]
        for suffix in suffixes[:2]:
            variations.append(f"{query} {suffix}")
        
        return "\n".join(variations)

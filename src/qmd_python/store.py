"""QMD Python - Core store module for document indexing and retrieval

Enhanced with:
- Token-level chunking using AutoTokenizer
- Async chunk_document_by_tokens() method
"""

import asyncio
import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sqlite_vec

# Chunking configuration
CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = int(CHUNK_SIZE_TOKENS * 0.15)  # 120 tokens

# RRF configuration
RRF_K = 60


class Document:
    """Represents a document in the index"""

    def __init__(
        self, filepath: str, title: str, content: str, hash: str, collection: str, modified_at: str
    ):
        self.filepath = filepath
        self.title = title
        self.content = content
        self.hash = hash
        self.collection = collection
        self.modified_at = modified_at

    @property
    def docid(self) -> str:
        """Short document ID (first 6 chars of hash)"""
        return self.hash[:6]


class SearchResult:
    """Represents a search result"""

    def __init__(
        self,
        document: Document,
        score: float,
        source: str,
        chunk_pos: int = 0,
        chunk_text: str = "",
    ):
        self.document = document
        self.score = score
        self.source = source  # 'fts' or 'vec'
        self.chunk_pos = chunk_pos
        self.chunk_text = chunk_text


class Store:
    """Main store class for document indexing and retrieval"""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            cache_dir = Path.home() / ".cache" / "qmd-python"
            cache_dir.mkdir(parents=True, exist_ok=True)
            db_path = str(cache_dir / "index.sqlite")

        self.db_path = db_path
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row

        # Enable extension loading
        self.db.enable_load_extension(True)

        # Load sqlite-vec extension
        try:
            sqlite_vec.load(self.db)
            self._vec_enabled = True
        except sqlite3.OperationalError as e:
            # Extension loading failed
            print(f"Warning: sqlite-vec extension not loaded: {e}")
            self._vec_enabled = False

        # Enable WAL mode for better concurrency
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA foreign_keys = ON")

        # Tokenizer cache (lazy loaded)
        self._tokenizer = None
        self._tokenizer_model = None

        self._init_schema()

    def _init_schema(self):
        """Initialize database schema"""
        # Collections table
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                glob_pattern TEXT NOT NULL DEFAULT '**/*.md',
                created_at TEXT NOT NULL
            )
        """)

        # Content table (content-addressable storage)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS content (
                hash TEXT PRIMARY KEY,
                doc TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Documents table
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection TEXT NOT NULL,
                path TEXT NOT NULL,
                title TEXT NOT NULL,
                hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                modified_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE CASCADE,
                UNIQUE(collection, path)
            )
        """)

        # Indexes
        self.db.execute("""
            CREATE INDEX IF NOT EXISTS idx_docs_collection 
            ON documents(collection, active)
        """)
        self.db.execute("""
            CREATE INDEX IF NOT EXISTS idx_docs_hash 
            ON documents(hash)
        """)

        # FTS5 virtual table
        self.db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                filepath, title, body,
                tokenize='porter unicode61'
            )
        """)

        # FTS triggers
        self.db.execute("""
            CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents
            WHEN new.active = 1
            BEGIN
                INSERT INTO documents_fts(rowid, filepath, title, body)
                SELECT
                    new.id,
                    new.collection || '/' || new.path,
                    new.title,
                    (SELECT doc FROM content WHERE hash = new.hash);
            END
        """)

        self.db.execute("""
            CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents
            BEGIN
                DELETE FROM documents_fts WHERE rowid = old.id;
            END
        """)

        self.db.execute("""
            CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents
            BEGIN
                DELETE FROM documents_fts WHERE rowid = old.id AND new.active = 0;
                INSERT OR REPLACE INTO documents_fts(rowid, filepath, title, body)
                SELECT
                    new.id,
                    new.collection || '/' || new.path,
                    new.title,
                    (SELECT doc FROM content WHERE hash = new.hash)
                WHERE new.active = 1;
            END
        """)

        # Content vectors metadata
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS content_vectors (
                hash TEXT NOT NULL,
                seq INTEGER NOT NULL DEFAULT 0,
                pos INTEGER NOT NULL DEFAULT 0,
                model TEXT NOT NULL,
                embedded_at TEXT NOT NULL,
                PRIMARY KEY (hash, seq)
            )
        """)

        self.db.commit()

    def _get_tokenizer(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Lazy load tokenizer for token-level chunking"""
        if self._tokenizer is None or self._tokenizer_model != model_name:
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
                self._tokenizer_model = model_name
            except ImportError:
                raise ImportError(
                    "transformers library required for token-level chunking. "
                    "Install with: pip install transformers"
                )
        return self._tokenizer

    def ensure_vec_table(self, dimensions: int):
        """Ensure vector table exists with correct dimensions"""
        if not self._vec_enabled:
            raise RuntimeError("Vector features not available - sqlite-vec extension not loaded")

        cursor = self.db.execute("""
            SELECT sql FROM sqlite_master 
            WHERE type='table' AND name='vectors_vec'
        """)
        row = cursor.fetchone()

        if row:
            # Check if dimensions match
            sql = row[0]
            import re

            match = re.search(r"float\[(\d+)\]", sql)
            if match and int(match.group(1)) == dimensions:
                return
            # Drop and recreate if dimensions don't match
            self.db.execute("DROP TABLE IF EXISTS vectors_vec")

        # Create vector table
        self.db.execute(f"""
            CREATE VIRTUAL TABLE vectors_vec USING vec0(
                hash_seq TEXT PRIMARY KEY,
                embedding float[{dimensions}] distance_metric=cosine
            )
        """)
        self.db.commit()

    def add_collection(self, name: str, path: str, glob_pattern: str = "**/*.md"):
        """Add a document collection"""
        now = datetime.now().isoformat()
        self.db.execute(
            """
            INSERT OR REPLACE INTO collections (name, path, glob_pattern, created_at)
            VALUES (?, ?, ?, ?)
        """,
            (name, str(Path(path).resolve()), glob_pattern, now),
        )
        self.db.commit()

    def list_collections(self) -> List[Dict[str, Any]]:
        """List all collections"""
        cursor = self.db.execute("""
            SELECT c.*, COUNT(d.id) as doc_count
            FROM collections c
            LEFT JOIN documents d ON d.collection = c.name AND d.active = 1
            GROUP BY c.name
        """)
        return [dict(row) for row in cursor.fetchall()]

    def remove_collection(self, name: str):
        """Remove a collection and its documents"""
        # Deactivate documents
        self.db.execute(
            """
            UPDATE documents SET active = 0 WHERE collection = ?
        """,
            (name,),
        )
        # Remove collection
        self.db.execute("DELETE FROM collections WHERE name = ?", (name,))
        self.db.commit()

        # Cleanup orphaned content
        self.cleanup_orphaned()

    @staticmethod
    def compute_hash(content: str) -> str:
        """Compute SHA256 hash of content"""
        return hashlib.sha256(content.encode()).hexdigest()

    @staticmethod
    def extract_title(content: str, filename: str) -> str:
        """Extract title from document content"""
        # Try to find first heading
        lines = content.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("# "):
                return line[2:].strip()
            if line.startswith("## "):
                return line[3:].strip()
        # Fallback to filename
        return Path(filename).stem

    def index_document(
        self, collection: str, path: str, content: str, modified_at: Optional[str] = None
    ) -> bool:
        """Index a single document"""
        if modified_at is None:
            modified_at = datetime.now().isoformat()

        # Compute hash and extract title
        content_hash = self.compute_hash(content)
        title = self.extract_title(content, path)
        now = datetime.now().isoformat()

        # Check if document already exists
        cursor = self.db.execute(
            """
            SELECT id, hash FROM documents 
            WHERE collection = ? AND path = ? AND active = 1
        """,
            (collection, path),
        )
        existing = cursor.fetchone()

        if existing:
            if existing["hash"] == content_hash:
                return False  # No change
            # Update existing document
            self.db.execute(
                """
                UPDATE documents 
                SET title = ?, hash = ?, modified_at = ?
                WHERE id = ?
            """,
                (title, content_hash, modified_at, existing["id"]),
            )
        else:
            # Insert content
            self.db.execute(
                """
                INSERT OR IGNORE INTO content (hash, doc, created_at)
                VALUES (?, ?, ?)
            """,
                (content_hash, content, now),
            )

            # Insert document
            self.db.execute(
                """
                INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
                VALUES (?, ?, ?, ?, ?, ?, 1)
            """,
                (collection, path, title, content_hash, now, modified_at),
            )

        self.db.commit()
        return True

    def index_collection(self, collection_name: str) -> int:
        """Index all documents in a collection"""
        cursor = self.db.execute(
            """
            SELECT * FROM collections WHERE name = ?
        """,
            (collection_name,),
        )
        coll = cursor.fetchone()
        if not coll:
            raise ValueError(f"Collection '{collection_name}' not found")

        coll_path = Path(coll["path"])
        glob_pattern = coll["glob_pattern"]

        # Find all matching files
        files = list(coll_path.glob(glob_pattern))
        files = [f for f in files if f.is_file()]

        indexed = 0
        for file_path in files:
            try:
                content = file_path.read_text(encoding="utf-8")
                rel_path = str(file_path.relative_to(coll_path))
                modified_at = datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()

                if self.index_document(collection_name, rel_path, content, modified_at):
                    indexed += 1
            except Exception as e:
                print(f"Error indexing {file_path}: {e}")

        return indexed

    def chunk_document(
        self, content: str, max_chars: int = 3200, overlap_chars: int = 480
    ) -> List[Dict[str, Any]]:
        """Chunk document into overlapping pieces (character-based)"""
        if len(content) <= max_chars:
            return [{"text": content, "pos": 0}]

        chunks = []
        char_pos = 0

        while char_pos < len(content):
            end_pos = min(char_pos + max_chars, len(content))

            # Try to find good break point
            if end_pos < len(content):
                slice_text = content[char_pos:end_pos]
                search_start = int(len(slice_text) * 0.7)
                search_slice = slice_text[search_start:]

                # Priority: paragraph > sentence > line > word
                break_offset = -1
                para_break = search_slice.rfind("\n\n")
                if para_break >= 0:
                    break_offset = search_start + para_break + 2
                else:
                    for delim in [". ", "?.", "!\n", "\n"]:
                        idx = search_slice.rfind(delim)
                        if idx >= 0:
                            break_offset = search_start + idx + len(delim)
                            break
                    if break_offset < 0:
                        space_break = search_slice.rfind(" ")
                        if space_break >= 0:
                            break_offset = search_start + space_break + 1

                if break_offset > 0:
                    end_pos = char_pos + break_offset

            # Ensure progress
            if end_pos <= char_pos:
                end_pos = min(char_pos + max_chars, len(content))

            chunks.append({"text": content[char_pos:end_pos], "pos": char_pos})

            if end_pos >= len(content):
                break

            char_pos = end_pos - overlap_chars
            if char_pos <= chunks[-1]["pos"]:
                char_pos = end_pos

        return chunks

    def chunk_document_by_tokens(
        self,
        content: str,
        max_tokens: int = CHUNK_SIZE_TOKENS,
        overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
        tokenizer_model: str = "BAAI/bge-small-en-v1.5",
    ) -> List[Dict[str, Any]]:
        """
        Chunk document using actual token counts from AutoTokenizer.
        
        Args:
            content: Document content to chunk
            max_tokens: Maximum tokens per chunk
            overlap_tokens: Number of overlapping tokens between chunks
            tokenizer_model: HuggingFace model name for tokenizer
            
        Returns:
            List of chunk dicts with 'text', 'pos', and 'token_count'
        """
        tokenizer = self._get_tokenizer(tokenizer_model)
        
        # Tokenize the entire content
        encoding = tokenizer.encode(content, add_special_tokens=False)
        total_tokens = len(encoding)
        
        if total_tokens <= max_tokens:
            return [{
                "text": content,
                "pos": 0,
                "token_count": total_tokens,
                "tokenizer": tokenizer_model
            }]
        
        chunks = []
        token_pos = 0
        
        while token_pos < total_tokens:
            # Calculate end position in tokens
            end_token_pos = min(token_pos + max_tokens, total_tokens)
            
            # Try to find good break point (sentence/paragraph boundary)
            if end_token_pos < total_tokens:
                # Look at last 30% of tokens for boundary
                search_start = token_pos + int(max_tokens * 0.7)
                search_end = end_token_pos
                
                # Decode search window to find boundaries
                search_tokens = encoding[search_start:search_end]
                search_text = tokenizer.decode(search_tokens)
                
                # Priority: paragraph > sentence > line > word
                break_offset = -1
                para_break = search_text.rfind("\n\n")
                if para_break >= 0:
                    break_offset = para_break + 2
                else:
                    for delim in [". ", "? ", "! ", "\n"]:
                        idx = search_text.rfind(delim)
                        if idx >= 0:
                            break_offset = idx + len(delim)
                            break
                    if break_offset < 0:
                        space_break = search_text.rfind(" ")
                        if space_break >= 0:
                            break_offset = space_break + 1
                
                if break_offset > 0:
                    # Calculate new end position in tokens
                    text_to_break = search_text[:break_offset]
                    tokens_to_break = tokenizer.encode(text_to_break, add_special_tokens=False)
                    end_token_pos = search_start + len(tokens_to_break)
            
            # Ensure progress
            if end_token_pos <= token_pos:
                end_token_pos = min(token_pos + max_tokens, total_tokens)
            
            # Extract chunk tokens
            chunk_tokens = encoding[token_pos:end_token_pos]
            chunk_text = tokenizer.decode(chunk_tokens)
            
            # Calculate character position
            char_pos = len(tokenizer.decode(encoding[:token_pos]))
            
            chunks.append({
                "text": chunk_text,
                "pos": char_pos,
                "token_count": len(chunk_tokens),
                "tokenizer": tokenizer_model
            })
            
            if end_token_pos >= total_tokens:
                break
            
            # Move position back by overlap
            token_pos = end_token_pos - overlap_tokens
            if token_pos <= chunks[-1]["pos"]:
                token_pos = end_token_pos
        
        return chunks

    async def chunk_document_by_tokens_async(
        self,
        content: str,
        max_tokens: int = CHUNK_SIZE_TOKENS,
        overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
        tokenizer_model: str = "BAAI/bge-small-en-v1.5",
    ) -> List[Dict[str, Any]]:
        """
        Async version of chunk_document_by_tokens.
        Runs tokenization in a thread pool to avoid blocking.
        
        Args:
            content: Document content to chunk
            max_tokens: Maximum tokens per chunk
            overlap_tokens: Number of overlapping tokens between chunks
            tokenizer_model: HuggingFace model name for tokenizer
            
        Returns:
            List of chunk dicts with 'text', 'pos', and 'token_count'
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.chunk_document_by_tokens,
            content,
            max_tokens,
            overlap_tokens,
            tokenizer_model
        )

    def estimate_tokens(self, text: str, tokenizer_model: str = "BAAI/bge-small-en-v1.5") -> int:
        """
        Estimate token count for a given text.
        
        Args:
            text: Text to count tokens for
            tokenizer_model: HuggingFace model name for tokenizer
            
        Returns:
            Number of tokens
        """
        tokenizer = self._get_tokenizer(tokenizer_model)
        encoding = tokenizer.encode(text, add_special_tokens=False)
        return len(encoding)

    def search_fts(
        self, query: str, limit: int = 20, collection: Optional[str] = None
    ) -> List[SearchResult]:
        """Full-text search using BM25"""
        # Build FTS5 query
        terms = query.split()
        if not terms:
            return []

        if len(terms) == 1:
            fts_query = f'"{terms[0]}"*'
        else:
            fts_query = " AND ".join([f'"{t}"*' for t in terms])

        sql = """
            SELECT
                d.collection || '/' || d.path as filepath,
                d.title,
                c.doc as content,
                d.hash,
                d.modified_at,
                bm25(documents_fts, 10.0, 1.0) as bm25_score
            FROM documents_fts f
            JOIN documents d ON d.id = f.rowid
            JOIN content c ON c.hash = d.hash
            WHERE documents_fts MATCH ? AND d.active = 1
        """
        params = [fts_query]

        if collection:
            sql += " AND d.collection = ?"
            params.append(collection)

        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(limit)

        cursor = self.db.execute(sql, params)
        results = []

        for row in cursor:
            # Convert BM25 score (negative, lower is better) to 0-1 range
            bm25_score = abs(row["bm25_score"])
            score = bm25_score / (1 + bm25_score)

            doc = Document(
                filepath=row["filepath"],
                title=row["title"],
                content=row["content"],
                hash=row["hash"],
                collection=row["filepath"].split("/")[0],
                modified_at=row["modified_at"],
            )

            results.append(SearchResult(doc, score, "fts"))

        return results

    def search_vec(
        self,
        query_embedding: List[float],
        model_name: str,
        limit: int = 20,
        collection: Optional[str] = None,
    ) -> List[SearchResult]:
        """Vector similarity search"""
        # Check if vector table exists
        cursor = self.db.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='vectors_vec'
        """)
        if not cursor.fetchone():
            return []

        # Search vectors
        query_vec = sqlite_vec.serialize_float32(query_embedding)

        try:
            cursor = self.db.execute(
                """
                SELECT hash_seq, distance
                FROM vectors_vec
                WHERE embedding MATCH ? AND k = ?
            """,
                (query_vec, limit * 3),
            )

            vec_results = cursor.fetchall()
            if not vec_results:
                return []

            # Build hash_seq to distance map
            distance_map = {r[0]: r[1] for r in vec_results}
            hash_seqs = list(distance_map.keys())

            # Get document info
            placeholders = ",".join(["?" for _ in hash_seqs])
            sql = f"""
                SELECT
                    cv.hash || '_' || cv.seq as hash_seq,
                    cv.hash,
                    cv.pos,
                    d.collection || '/' || d.path as filepath,
                    d.title,
                    c.doc as content,
                    d.modified_at
                FROM content_vectors cv
                JOIN documents d ON d.hash = cv.hash AND d.active = 1
                JOIN content c ON c.hash = d.hash
                WHERE cv.hash || '_' || cv.seq IN ({placeholders})
            """
            params = hash_seqs

            if collection:
                sql += " AND d.collection = ?"
                params = hash_seqs + [collection]

            cursor = self.db.execute(sql, params)

            # Deduplicate by filepath, keep best distance
            seen = {}
            for row in cursor:
                hs = row["hash_seq"]
                distance = distance_map.get(hs, 1.0)
                filepath = row["filepath"]

                if filepath not in seen or distance < seen[filepath]["distance"]:
                    seen[filepath] = {"row": row, "distance": distance}

            # Sort by distance and create results
            sorted_items = sorted(seen.items(), key=lambda x: x[1]["distance"])
            results = []

            for filepath, item in sorted_items[:limit]:
                row = item["row"]
                distance = item["distance"]
                score = 1 - distance  # Cosine similarity

                doc = Document(
                    filepath=filepath,
                    title=row["title"],
                    content=row["content"],
                    hash=row["hash"],
                    collection=filepath.split("/")[0],
                    modified_at=row["modified_at"],
                )

                results.append(
                    SearchResult(
                        doc,
                        score,
                        "vec",
                        chunk_pos=row["pos"],
                        chunk_text=row["content"][row["pos"] : row["pos"] + 500],
                    )
                )

            return results

        except Exception as e:
            print(f"Vector search error: {e}")
            return []

    @staticmethod
    def reciprocal_rank_fusion(
        result_lists: List[List[SearchResult]],
        weights: Optional[List[float]] = None,
        k: int = RRF_K,
    ) -> List[SearchResult]:
        """Reciprocal Rank Fusion of multiple result lists"""
        if not result_lists:
            return []

        # Score accumulator: filepath -> (score, best_result)
        scores: Dict[str, Dict[str, Any]] = {}

        for list_idx, result_list in enumerate(result_lists):
            weight = weights[list_idx] if weights and list_idx < len(weights) else 1.0

            for rank, result in enumerate(result_list):
                filepath = result.document.filepath
                rrf_score = weight / (k + rank + 1)

                if filepath in scores:
                    scores[filepath]["score"] += rrf_score
                    scores[filepath]["top_rank"] = min(scores[filepath]["top_rank"], rank)
                    # Keep the result with best individual score
                    if result.score > scores[filepath]["result"].score:
                        scores[filepath]["result"] = result
                else:
                    scores[filepath] = {"score": rrf_score, "top_rank": rank, "result": result}

        # Apply top-rank bonus
        for item in scores.values():
            if item["top_rank"] == 0:
                item["score"] += 0.05
            elif item["top_rank"] <= 2:
                item["score"] += 0.02

        # Sort by RRF score
        sorted_items = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)

        # Create fused results
        fused = []
        for filepath, item in sorted_items:
            result = item["result"]
            result.score = item["score"]
            fused.append(result)

        return fused

    def hybrid_search(
        self,
        query: str,
        embedding_model,
        limit: int = 10,
        collection: Optional[str] = None,
        reranker=None,
        query_expander=None,
        num_expansions: int = 2,
    ) -> List[SearchResult]:
        """
        Hybrid search: BM25 + Vector + RRF fusion + optional reranking + query expansion

        Args:
            query: User search query
            embedding_model: Model for generating query embeddings
            limit: Number of results to return
            collection: Optional collection filter
            reranker: Optional reranker for result refinement
            query_expander: Optional query expander for multi-query retrieval
            num_expansions: Number of query variations to generate (default: 2)
        """
        from .query_expansion import QueryExpander

        # Initialize default expander if not provided
        if query_expander is None:
            query_expander = QueryExpander()

        # Expand query into multiple variations
        expanded_queries = query_expander.expand(query, num_variations=num_expansions)

        # Collect results from all query variations
        all_fts_results = []
        all_vec_results = []

        for eq in expanded_queries:
            # BM25 search for this query variation
            fts_results = self.search_fts(eq.text, limit=limit * 2, collection=collection)
            # Apply weight to scores
            for r in fts_results:
                r.score *= eq.weight
            all_fts_results.append(fts_results)

            # Vector search for this query variation
            query_embedding = embedding_model.encode(eq.text)
            vec_results = self.search_vec(
                query_embedding.tolist(),
                embedding_model.model_name,
                limit=limit * 2,
                collection=collection,
            )
            # Apply weight to scores
            for r in vec_results:
                r.score *= eq.weight
            all_vec_results.append(vec_results)

        # Flatten all result lists for RRF fusion
        all_result_lists = []
        for i, eq in enumerate(expanded_queries):
            if i == 0:  # Original query gets higher weight (2x)
                all_result_lists.extend([all_fts_results[i], all_vec_results[i]])
                all_result_lists.extend([all_fts_results[i], all_vec_results[i]])  # Double weight
            else:
                all_result_lists.extend([all_fts_results[i], all_vec_results[i]])

        # RRF fusion of all result lists
        fused = self.reciprocal_rank_fusion(all_result_lists, weights=None)

        # If reranker is provided, do chunked reranking using ORIGINAL query
        if reranker and fused:
            return self._rerank_results(query, fused, reranker, limit)

        return fused[:limit]

    def _rerank_results(
        self, query: str, results: List[SearchResult], reranker, limit: int
    ) -> List[SearchResult]:
        """Rerank results using cross-encoder with position-aware blending"""
        # Take top candidates for reranking
        candidates = results[: min(30, len(results))]

        # Chunk documents and select best chunk for each
        docs_to_rerank = []
        chunk_info = []  # (result_index, chunk_text)

        for idx, result in enumerate(candidates):
            content = result.document.content

            # If already have chunk text from vector search, use it
            if result.chunk_text:
                chunk_text = result.chunk_text[:500]
            else:
                # Get first chunk
                chunks = self.chunk_document(content, max_chars=500, overlap_chars=0)
                chunk_text = chunks[0]["text"] if chunks else content[:500]

            docs_to_rerank.append(chunk_text)
            chunk_info.append((idx, chunk_text))

        # Get reranker scores
        reranked = reranker.rerank(query, docs_to_rerank)

        # Position-aware blending with original RRF scores
        blended = []
        for doc_idx, rerank_score in reranked:
            original_result = candidates[doc_idx]
            rrf_rank = doc_idx

            # Determine RRF weight based on rank
            if rrf_rank < 3:
                rrf_weight = 0.75
            elif rrf_rank < 10:
                rrf_weight = 0.60
            else:
                rrf_weight = 0.40

            # Normalize RRF score (capped at 1.0)
            rrf_score = min(original_result.score, 1.0)

            # Blend scores
            blended_score = rrf_weight * rrf_score + (1 - rrf_weight) * rerank_score

            # Create new result with blended score
            new_result = SearchResult(
                document=original_result.document,
                score=blended_score,
                source=f"{original_result.source}+rerank",
                chunk_pos=original_result.chunk_pos,
                chunk_text=chunk_info[doc_idx][1],
            )
            blended.append(new_result)

        # Sort by blended score and return top results
        blended.sort(key=lambda x: x.score, reverse=True)
        return blended[:limit]

    def get_document(self, filepath: str) -> Optional[Document]:
        """Get a document by filepath"""
        cursor = self.db.execute(
            """
            SELECT
                d.collection || '/' || d.path as filepath,
                d.title,
                c.doc as content,
                d.hash,
                d.collection,
                d.modified_at
            FROM documents d
            JOIN content c ON c.hash = d.hash
            WHERE d.collection || '/' || d.path = ? AND d.active = 1
        """,
            (filepath,),
        )

        row = cursor.fetchone()
        if not row:
            return None

        return Document(
            filepath=row["filepath"],
            title=row["title"],
            content=row["content"],
            hash=row["hash"],
            collection=row["collection"],
            modified_at=row["modified_at"],
        )

    def cleanup_orphaned(self):
        """Remove orphaned content and vectors"""
        # Delete orphaned content
        self.db.execute("""
            DELETE FROM content
            WHERE hash NOT IN (SELECT DISTINCT hash FROM documents WHERE active = 1)
        """)

        # Delete orphaned vectors
        self.db.execute("""
            DELETE FROM content_vectors
            WHERE hash NOT IN (SELECT DISTINCT hash FROM documents WHERE active = 1)
        """)

        self.db.commit()

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics"""
        cursor = self.db.execute("""
            SELECT COUNT(*) FROM documents WHERE active = 1
        """)
        total_docs = cursor.fetchone()[0]

        cursor = self.db.execute("""
            SELECT COUNT(DISTINCT hash) FROM content_vectors
        """)
        embedded_docs = cursor.fetchone()[0]

        collections = self.list_collections()

        return {
            "total_documents": total_docs,
            "embedded_documents": embedded_docs,
            "collections": collections,
        }

    def close(self):
        """Close database connection"""
        self.db.close()

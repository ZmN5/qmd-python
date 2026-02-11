"""QMD Python - Indexer module for generating embeddings"""

from typing import Optional
from pathlib import Path
from datetime import datetime
from rich.progress import Progress, SpinnerColumn, TextColumn

from .store import Store
from .embeddings import EmbeddingModel


class Indexer:
    """Handles document chunking and embedding generation"""
    
    def __init__(self, store: Store, model: Optional[EmbeddingModel] = None):
        self.store = store
        self.model = model or EmbeddingModel()
        
        # Ensure vector table exists with correct dimensions
        self.store.ensure_vec_table(self.model.dimensions)
    
    def get_pending_hashes(self) -> list:
        """Get hashes that need embedding"""
        cursor = self.store.db.execute("""
            SELECT DISTINCT d.hash, c.doc
            FROM documents d
            JOIN content c ON c.hash = d.hash
            LEFT JOIN content_vectors v ON d.hash = v.hash AND v.seq = 0
            WHERE d.active = 1 AND v.hash IS NULL
        """)
        return cursor.fetchall()
    
    def embed_document(self, content_hash: str, content: str) -> int:
        """Embed a single document, chunking if necessary"""
        # Chunk the document
        chunks = self.store.chunk_document(content)
        
        # Prepare texts with format
        texts = []
        for chunk in chunks:
            # Format: title | text
            text = chunk['text']
            formatted = f"title: none | text: {text[:500]}"
            texts.append(formatted)
        
        # Generate embeddings
        embeddings = self.model.encode_documents(texts)
        
        # Store embeddings
        now = datetime.now().isoformat()
        inserted = 0
        
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            hash_seq = f"{content_hash}_{idx}"
            
            # Insert into vectors_vec table
            import sqlite_vec
            vec_blob = sqlite_vec.serialize_float32(embedding.tolist())
            
            try:
                self.store.db.execute("""
                    INSERT OR REPLACE INTO vectors_vec (hash_seq, embedding)
                    VALUES (?, ?)
                """, (hash_seq, vec_blob))
                
                # Insert metadata
                self.store.db.execute("""
                    INSERT OR REPLACE INTO content_vectors 
                    (hash, seq, pos, model, embedded_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (content_hash, idx, chunk['pos'], self.model.model_name, now))
                
                inserted += 1
            except Exception as e:
                print(f"Error inserting embedding: {e}")
        
        self.store.db.commit()
        return inserted
    
    def index_all(self, collection: Optional[str] = None):
        """Index all pending documents"""
        pending = self.get_pending_hashes()
        
        if not pending:
            print("No documents need embedding.")
            return 0
        
        total_chunks = 0
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True
        ) as progress:
            task = progress.add_task(
                f"Embedding {len(pending)} documents...",
                total=len(pending)
            )
            
            for row in pending:
                try:
                    chunks = self.embed_document(row['hash'], row['doc'])
                    total_chunks += chunks
                    progress.advance(task)
                except Exception as e:
                    print(f"Error embedding {row['hash'][:8]}: {e}")
        
        print(f"Embedded {len(pending)} documents ({total_chunks} chunks)")
        return total_chunks
    
    def reset_embeddings(self):
        """Clear all embeddings"""
        self.store.db.execute("DELETE FROM content_vectors")
        self.store.db.execute("DROP TABLE IF EXISTS vectors_vec")
        self.store.db.commit()
        print("All embeddings cleared. Run 'qmd embed' to regenerate.")

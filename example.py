#!/usr/bin/env python3
"""
QMD Python - Quick Example

This example demonstrates the basic usage of QMD Python.
"""

from qmd_python import Store, EmbeddingModel, Indexer

def main():
    # Initialize store
    store = Store()
    
    # Add a collection
    print("Adding collection...")
    store.add_collection("notes", "./sample_docs", "**/*.md")
    
    # Index documents
    print("Indexing documents...")
    count = store.index_collection("notes")
    print(f"Indexed {count} documents")
    
    # Generate embeddings
    print("Generating embeddings...")
    model = EmbeddingModel()
    indexer = Indexer(store, model)
    chunks = indexer.index_all()
    print(f"Generated {chunks} embeddings")
    
    # Search examples
    print("\n" + "="*50)
    print("BM25 Search:")
    results = store.search_fts("machine learning", limit=3)
    for r in results:
        print(f"  {r.score:.2f} - {r.document.title}")
    
    print("\nVector Search:")
    query_emb = model.encode("machine learning")
    results = store.search_vec(query_emb.tolist(), model.model_name, limit=3)
    for r in results:
        print(f"  {r.score:.2f} - {r.document.title}")
    
    print("\nHybrid Search:")
    results = store.hybrid_search("machine learning", model, limit=3)
    for r in results:
        print(f"  {r.score:.2f} - {r.document.title}")
    
    store.close()


if __name__ == "__main__":
    main()

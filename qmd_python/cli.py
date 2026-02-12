"""QMD Python - CLI interface"""

import click
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from typing import Optional

from .store import Store
from .embeddings import EmbeddingModel
from .indexer import Indexer

console = Console()


def get_store() -> Store:
    """Get or create store instance"""
    return Store()


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """QMD Python - Query Markup Documents
    
    A minimal local document search engine.
    """
    pass


# =============================================================================
# Collection Commands
# =============================================================================

@cli.group()
def collection():
    """Manage document collections"""
    pass


@collection.command(name="add")
@click.argument("path", type=click.Path(exists=True, file_okay=False))
@click.option("--name", "-n", required=True, help="Collection name")
@click.option("--pattern", "-p", default="**/*.md", help="File glob pattern")
def add_collection(path: str, name: str, pattern: str):
    """Add a document collection"""
    store = get_store()
    store.add_collection(name, path, pattern)
    
    # Auto-index
    with console.status(f"[bold green]Indexing collection '{name}'..."):
        count = store.index_collection(name)
    
    console.print(f"✓ Added collection '{name}' with {count} documents")


@collection.command(name="list")
def list_collections():
    """List all collections"""
    store = get_store()
    collections = store.list_collections()
    
    if not collections:
        console.print("No collections found. Use 'qmd collection add'")
        return
    
    table = Table(title="Collections")
    table.add_column("Name", style="cyan")
    table.add_column("Path", style="green")
    table.add_column("Pattern", style="yellow")
    table.add_column("Documents", justify="right")
    
    for coll in collections:
        table.add_row(
            coll['name'],
            str(coll['path'])[:50],
            coll['glob_pattern'],
            str(coll['doc_count'])
        )
    
    console.print(table)


@collection.command(name="remove")
@click.argument("name")
def remove_collection(name: str):
    """Remove a collection"""
    store = get_store()
    store.remove_collection(name)
    console.print(f"✓ Removed collection '{name}'")


# =============================================================================
# Index Commands
# =============================================================================

@cli.command()
@click.option("--collection", "-c", help="Only index specific collection")
def embed(collection: Optional[str]):
    """Generate vector embeddings for documents"""
    store = get_store()
    model = EmbeddingModel()
    indexer = Indexer(store, model)
    
    if collection:
        # Re-index specific collection
        with console.status(f"[bold green]Indexing collection '{collection}'..."):
            store.index_collection(collection)
    
    # Generate embeddings
    chunks = indexer.index_all()
    
    if chunks > 0:
        console.print(f"✓ Generated {chunks} embeddings")
    else:
        console.print("All documents already embedded.")


@cli.command()
def status():
    """Show index status"""
    store = get_store()
    stats = store.get_stats()
    
    panel_content = f"""
[bold]Documents:[/bold] {stats['total_documents']}
[bold]Embedded:[/bold] {stats['embedded_documents']}
    """
    
    console.print(Panel(panel_content, title="Index Status", border_style="blue"))
    
    if stats['collections']:
        table = Table(title="Collections")
        table.add_column("Name")
        table.add_column("Documents", justify="right")
        
        for coll in stats['collections']:
            table.add_row(coll['name'], str(coll['doc_count']))
        
        console.print(table)


# =============================================================================
# Search Commands
# =============================================================================

def display_results(results, query: str, show_full: bool = False):
    """Display search results"""
    if not results:
        console.print(f"[yellow]No results found for '{query}'[/yellow]")
        return
    
    for idx, result in enumerate(results, 1):
        doc = result.document
        score_pct = int(result.score * 100)
        
        # Color based on score
        if score_pct >= 70:
            score_color = "green"
        elif score_pct >= 40:
            score_color = "yellow"
        else:
            score_color = "dim"
        
        source_emoji = "🔍" if result.source == "fts" else "🧠"
        
        header = f"{idx}. {source_emoji} [{score_color}]{score_pct}%[/{score_color}] {doc.filepath}"
        console.print(f"\n[bold]{header}[/bold]")
        console.print(f"   [dim]Title:[/dim] {doc.title}")
        console.print(f"   [dim]DocID:[/dim] #{doc.docid}")
        
        # Show snippet
        content = doc.content
        if result.chunk_text:
            snippet = result.chunk_text[:300]
        else:
            # Find best snippet
            snippet = content[:300]
        
        if not show_full:
            console.print(f"   [dim]{snippet}...[/dim]")
        else:
            console.print(Panel(content[:2000], border_style="dim"))


@cli.command()
@click.argument("query")
@click.option("-n", default=10, help="Number of results")
@click.option("-c", "--collection", help="Search in specific collection")
@click.option("--full", is_flag=True, help="Show full document content")
def search(query: str, n: int, collection: Optional[str], full: bool):
    """BM25 full-text search"""
    store = get_store()
    
    with console.status("[bold green]Searching..."):
        results = store.search_fts(query, limit=n, collection=collection)
    
    console.print(f"\n[bold]Results for:[/bold] {query}")
    display_results(results, query, full)


@cli.command()
@click.argument("query")
@click.option("-n", default=10, help="Number of results")
@click.option("-c", "--collection", help="Search in specific collection")
@click.option("--full", is_flag=True, help="Show full document content")
def vsearch(query: str, n: int, collection: Optional[str], full: bool):
    """Vector semantic search"""
    store = get_store()
    model = EmbeddingModel()
    
    with console.status("[bold green]Generating embedding and searching..."):
        query_embedding = model.encode(query)
        results = store.search_vec(
            query_embedding.tolist(),
            model.model_name,
            limit=n,
            collection=collection
        )
    
    console.print(f"\n[bold]Vector results for:[/bold] {query}")
    display_results(results, query, full)


@cli.command()
@click.argument("query")
@click.option("-n", default=10, help="Number of results")
@click.option("-c", "--collection", help="Search in specific collection")
@click.option("--full", is_flag=True, help="Show full document content")
@click.option("--rerank", is_flag=True, help="Use Qwen reranker for better results")
@click.option("--rerank-model", default="Qwen/Qwen3-Reranker-0.6B", 
              help="Reranker model name (default: Qwen/Qwen3-Reranker-0.6B)")
@click.option("--expand", is_flag=True, help="Enable query expansion using local LLM (Qwen3)")
@click.option("--expansion-strategy", default="llm", 
              type=click.Choice(['simple', 'llm', 'hybrid']),
              help="Query expansion strategy (default: llm, uses local Qwen3 model)")
@click.option("--expansion-model", default="Qwen/Qwen3-1.7B",
              help="Model for query expansion (default: Qwen/Qwen3-1.7B)")
@click.option("--num-expansions", default=2, help="Number of query variations (default: 2)")
@click.option("--show-expanded", is_flag=True, help="Show expanded queries in output")
@click.option("--no-expansion-cache", is_flag=True, help="Disable query expansion cache")
def query(query: str, n: int, collection: Optional[str], full: bool, 
          rerank: bool, rerank_model: str,
          expand: bool, expansion_strategy: str, expansion_model: str,
          num_expansions: int, show_expanded: bool, no_expansion_cache: bool):
    """
    Hybrid search (BM25 + Vector + RRF fusion + query expansion + reranking)
    
    Query expansion uses local Qwen3 model to generate semantic variations of your query,
    improving recall by searching with multiple phrasings in parallel.
    
    Examples:
        qmd query "authentication flow"
        qmd query "deployment guide" --expand --show-expanded
        qmd query "machine learning" --expand --rerank
    """
    store = get_store()
    model = EmbeddingModel()
    
    # Setup reranker if requested
    reranker = None
    if rerank:
        try:
            from .reranker import QwenReranker
            with console.status(f"[bold green]Loading reranker ({rerank_model})..."):
                reranker = QwenReranker(model_name=rerank_model)
        except ImportError as e:
            console.print(f"[yellow]Warning: Could not load reranker: {e}[/yellow]")
            console.print("[dim]Falling back to hybrid search without reranking[/dim]")
        except Exception as e:
            console.print(f"[yellow]Warning: Reranker failed to load: {e}[/yellow]")
            console.print("[dim]Falling back to hybrid search without reranking[/dim]")
    
    # Setup query expander if requested
    query_expander = None
    if expand:
        from .query_expansion import QueryExpander
        
        with console.status(f"[bold green]Loading query expansion model ({expansion_model})..."):
            try:
                query_expander = QueryExpander(
                    strategy=expansion_strategy,
                    model_name=expansion_model,
                    use_cache=not no_expansion_cache
                )
                
                if show_expanded:
                    expanded = query_expander.expand(query, num_variations=num_expansions)
                    console.print("\n[dim]Expanded queries:[/dim]")
                    for i, eq in enumerate(expanded):
                        weight_str = f"(weight: {eq.weight}x)" if eq.weight != 1.0 else ""
                        source_str = f"[{eq.source}]" if eq.source != "original" else "[original]"
                        console.print(f"  {i+1}. {eq.text} {source_str} {weight_str}")
                    console.print()
            except Exception as e:
                console.print(f"[yellow]Warning: Could not load expansion model: {e}[/yellow]")
                console.print("[dim]Falling back to search without expansion[/dim]")
                query_expander = None
    
    with console.status("[bold green]Running hybrid search..."):
        results = store.hybrid_search(
            query, model, limit=n, 
            collection=collection,
            reranker=reranker,
            query_expander=query_expander,
            num_expansions=num_expansions
        )
    
    console.print(f"\n[bold]Hybrid results for:[/bold] {query}")
    if expand and query_expander:
        console.print(f"[dim](with query expansion: {expansion_strategy}, {expansion_model})[/dim]")
    if rerank and reranker:
        console.print(f"[dim](with {rerank_model})[/dim]")
    display_results(results, query, full)


# =============================================================================
# Document Commands
# =============================================================================

@cli.command()
@click.argument("filepath")
@click.option("-l", "--lines", default=50, help="Number of lines to show")
def get(filepath: str, lines: int):
    """Get a document by filepath"""
    store = get_store()
    doc = store.get_document(filepath)
    
    if not doc:
        console.print(f"[red]Document not found: {filepath}[/red]")
        return
    
    console.print(Panel(
        f"[bold]{doc.title}[/bold]\n[dim]{doc.filepath}[/dim]\n\n" +
        doc.content[:lines * 100],
        title=f"#{doc.docid}",
        border_style="blue"
    ))


def main():
    """Entry point"""
    cli()

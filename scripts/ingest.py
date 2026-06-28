#!/usr/bin/env python3
"""
Ingestion Script — Disease RAG System.

Usage:
    python scripts/ingest.py                        # Ingest default data/raw/
    python scripts/ingest.py --source path/to/docs  # Custom directory
    python scripts/ingest.py --reset               # Clear + re-ingest
    python scripts/ingest.py --stats               # Show collection stats only
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint
from loguru import logger

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Disease RAG — Document Ingestion Tool")
    parser.add_argument("--source", default="data/raw", help="Directory of documents to ingest")
    parser.add_argument("--file", help="Ingest a single file (e.g. data/raw/medquad.csv)")
    parser.add_argument("--limit", type=int, help="Max CSV rows to ingest (useful for MedQuAD)")
    parser.add_argument("--reset", action="store_true", help="Reset collection before ingesting")
    parser.add_argument("--stats", action="store_true", help="Show stats and exit")
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold cyan]🏥 Disease RAG — Ingestion Tool[/bold cyan]",
        border_style="cyan",
    ))

    from src.ingestion.pipeline import IngestionPipeline

    console.print("[yellow]Initializing ingestion pipeline...[/yellow]")
    pipeline = IngestionPipeline()

    stats_before = pipeline.collection_stats()
    console.print(f"[dim]Collection: {stats_before['collection_name']} | "
                  f"Existing chunks: {stats_before['total_documents']}[/dim]\n")

    if args.stats:
        _print_stats(pipeline)
        return

    if args.reset:
        console.print("[red]⚠️  Resetting collection (all data will be cleared)...[/red]")
        pipeline.reset_collection()
        console.print("[green]✓ Collection reset[/green]\n")

    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            console.print(f"[red]Error: File not found: {file_path}[/red]")
            sys.exit(1)
        files = [file_path]
        console.print(f"[bold]Ingesting single file:[/bold] [cyan]{file_path}[/cyan]")
    else:
        source_dir = Path(args.source)
        if not source_dir.exists():
            console.print(f"[red]Error: Source directory not found: {source_dir}[/red]")
            sys.exit(1)

        files = [f for f in source_dir.rglob("*") if f.suffix.lower() in pipeline.supported_formats]
        console.print(f"[bold]Found {len(files)} documents in[/bold] [cyan]{source_dir}[/cyan]")

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("File", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Chunks", justify="right")

    total_chunks = 0
    for file_path in files:
        size = f"{file_path.stat().st_size / 1024:.1f} KB"
        try:
            n = pipeline.ingest_file(file_path, limit=args.limit)
            table.add_row(file_path.name, size, "[green]✓ OK[/green]", str(n))
            total_chunks += n
        except Exception as e:
            table.add_row(file_path.name, size, "[red]✗ FAIL[/red]", f"[red]{e}[/red]")

    console.print(table)
    console.print(f"\n[bold green]✓ Ingestion complete[/bold green] | "
                  f"[bold]{total_chunks}[/bold] new chunks stored | "
                  f"Total in collection: [bold]{pipeline.collection_stats()['total_documents']}[/bold]")


def _print_stats(pipeline):
    stats = pipeline.collection_stats()
    sample = pipeline.collection.get(limit=500, include=["metadatas"])
    sources = list({m.get("source", "?") for m in (sample.get("metadatas") or [])})

    table = Table(title="Collection Statistics", header_style="bold cyan")
    table.add_column("Property", style="bold")
    table.add_column("Value", style="cyan")
    table.add_row("Collection", stats["collection_name"])
    table.add_row("Total Chunks", str(stats["total_documents"]))
    table.add_row("Indexed Sources", str(len(sources)))

    console.print(table)

    if sources:
        console.print("\n[bold]Indexed documents:[/bold]")
        for s in sorted(sources):
            console.print(f"  • {s}")


if __name__ == "__main__":
    main()

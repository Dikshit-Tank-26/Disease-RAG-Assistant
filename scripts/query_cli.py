#!/usr/bin/env python3
"""
Interactive CLI Query Tool — Disease RAG System.

Usage:
    python scripts/query_cli.py
    python scripts/query_cli.py --question "What causes malaria?"
    python scripts/query_cli.py --stream
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich import print as rprint

console = Console()


def run_query(question: str, stream: bool = False):
    from src.ingestion.pipeline import IngestionPipeline
    from src.retrieval.retriever import Retriever
    from src.generation.generator import RAGGenerator

    pipeline = IngestionPipeline()
    retriever = Retriever(pipeline.collection)
    generator = RAGGenerator(retriever)

    console.print(f"\n[bold cyan]Question:[/bold cyan] {question}\n")
    console.print("[yellow]Retrieving context...[/yellow]")

    if stream:
        console.print("[bold green]Answer:[/bold green]")
        for token in generator.generate_stream(question):
            print(token, end="", flush=True)
        print()
    else:
        response = generator.generate(question)
        console.print(Panel(
            Markdown(response.answer),
            title="[bold green]Answer[/bold green]",
            border_style="green",
        ))
        console.print(f"\n[dim]Sources: {', '.join(response.sources) or 'None'} | "
                      f"Chunks used: {response.chunks_used} | "
                      f"Model: {response.model}[/dim]")


def interactive_mode(stream: bool = False):
    from src.ingestion.pipeline import IngestionPipeline
    from src.retrieval.retriever import Retriever
    from src.generation.generator import RAGGenerator

    console.print(Panel.fit(
        "[bold cyan]🏥 Disease Information RAG System[/bold cyan]\n"
        "[dim]Type your question or 'quit' to exit[/dim]",
        border_style="cyan",
    ))

    pipeline = IngestionPipeline()
    retriever = Retriever(pipeline.collection)
    generator = RAGGenerator(retriever)

    stats = pipeline.collection_stats()
    console.print(f"[dim]Knowledge base: {stats['total_documents']} chunks indexed[/dim]\n")

    while True:
        question = Prompt.ask("[bold cyan]Question[/bold cyan]")
        if question.lower() in ("quit", "exit", "q"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if not question.strip():
            continue

        try:
            if stream:
                console.print("[bold green]Answer:[/bold green]")
                for token in generator.generate_stream(question):
                    print(token, end="", flush=True)
                print("\n")
            else:
                with console.status("[yellow]Thinking...[/yellow]"):
                    response = generator.generate(question)

                console.print(Panel(
                    Markdown(response.answer),
                    title="[bold green]Answer[/bold green]",
                    border_style="green",
                ))
                console.print(
                    f"[dim]📚 Sources: {', '.join(response.sources) or 'None'} | "
                    f"Chunks: {response.chunks_used} | "
                    f"Avg relevance: {response.metadata.get('avg_relevance', 0):.2f}[/dim]\n"
                )
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]\n")


def main():
    parser = argparse.ArgumentParser(description="Disease RAG — Interactive Query CLI")
    parser.add_argument("--question", "-q", help="Single question to answer")
    parser.add_argument("--stream", "-s", action="store_true", help="Stream the response")
    args = parser.parse_args()

    if args.question:
        run_query(args.question, stream=args.stream)
    else:
        interactive_mode(stream=args.stream)


if __name__ == "__main__":
    main()

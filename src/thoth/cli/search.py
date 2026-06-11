from __future__ import annotations

import json

import click

from thoth.cli.main import cli
from thoth.search.hybrid import HybridSearcher
from thoth.search.reranker import CrossEncoderReranker


@cli.command()
@click.argument("query")
@click.option("--top-k", default=10, help="Number of results")
@click.option("--no-rerank", is_flag=True, help="Skip reranking")
@click.option("--json-output", is_flag=True, help="Output as JSON")
def search(query: str, top_k: int, no_rerank: bool, json_output: bool):
    """Search the index."""
    reranker = None if no_rerank else CrossEncoderReranker()
    searcher = HybridSearcher(reranker=reranker)
    results = searcher.search(query=query, top_k=top_k, use_reranker=not no_rerank)

    if json_output:
        click.echo(json.dumps(results, indent=2, default=str))
    else:
        for i, r in enumerate(results, 1):
            source = r["_source"]["metadata"].get("source", "unknown")
            click.echo(f"{i:2d}. [{r['_score']:.4f}] {source}")
            click.echo(f"    {r['_source']['text'][:120]}...")
            click.echo()

from __future__ import annotations

import click

from thoth.cli.main import cli
from thoth.ingestion.pipeline import IngestionPipeline


@cli.command()
@click.argument("source")
@click.option("--batch", is_flag=True, help="Treat source as a file listing paths")
def ingest(source: str, batch: bool):
    """Ingest a document or directory into the search index."""
    pipeline = IngestionPipeline()
    if batch:
        with open(source) as f:
            sources = [line.strip() for line in f if line.strip()]
        result = pipeline.run_batch(sources)
    else:
        result = pipeline.run(source)

    click.echo(f"Indexed: {result['indexed']}, Failed: {result['failed']}")

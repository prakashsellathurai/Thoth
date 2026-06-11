from __future__ import annotations

import click

from thoth.cli.main import cli
from thoth.ingestion.indexer import INDEX_NAME, create_index


@cli.group()
def index():
    """Manage search indices."""


@index.command()
def list():
    """List all indices."""
    click.echo(f"Index: {INDEX_NAME}")


@index.command()
@click.confirmation_option(prompt="Delete and recreate the index?")
def recreate():
    """Delete and recreate the index."""
    create_index(force=True)
    click.echo(f"Index '{INDEX_NAME}' created.")

from __future__ import annotations

import click


@click.group()
def cli():
    """Thoth — Enterprise RAG Search Engine."""


@cli.command()
def version():
    """Print the version."""
    click.echo("thoth v0.1.0")

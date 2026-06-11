#!/usr/bin/env python3
"""Run evaluation against a labeled dataset.

Usage: python scripts/evaluate.py data/sample_queries.jsonl --compare
"""
from thoth.cli.main import cli

if __name__ == "__main__":
    cli()

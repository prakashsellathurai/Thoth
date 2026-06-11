from __future__ import annotations

import click

from thoth.cli.main import cli
from thoth.evaluation.dataset import EvalDataset
from thoth.evaluation.evaluator import Evaluator
from thoth.evaluation.report import generate_report
from thoth.search.hybrid import HybridSearcher
from thoth.search.reranker import CrossEncoderReranker


@cli.command()
@click.argument("dataset_path")
@click.option("--top-k", default=10, help="Evaluation depth")
@click.option("--compare", is_flag=True, help="Compare BM25 vs vector vs hybrid")
@click.option("--output", "-o", help="Save report to file")
def evaluate(dataset_path: str, top_k: int, compare: bool, output: str | None):
    """Evaluate search quality against a labeled dataset."""
    dataset = EvalDataset.from_jsonl(dataset_path)
    reranker = CrossEncoderReranker()
    searcher = HybridSearcher(reranker=reranker)
    evaluator = Evaluator(searcher)

    if compare:
        results = evaluator.compare_strategies(dataset, top_k=top_k)
    else:
        results = evaluator.evaluate(dataset, top_k=top_k)

    report = generate_report(results, output_path=output)
    click.echo(report)

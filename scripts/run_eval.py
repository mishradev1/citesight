"""CLI: run the retrieval eval harness against the ingested index.

    python scripts/run_eval.py --golden evals/golden_set.sample.jsonl
"""

from __future__ import annotations

import argparse

from citesight.config import get_settings
from citesight.evaluation.datasets import load_golden
from citesight.evaluation.harness import compare_ab, run_retrieval_eval
from citesight.indexing.stores import InMemoryBM25Index
from citesight.retrieval.hybrid import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CiteSight retrieval eval.")
    parser.add_argument("--golden", default="evals/golden_set.sample.jsonl")
    args = parser.parse_args()

    settings = get_settings()
    index_path = settings.data_dir / "pages.jsonl"
    if not index_path.exists():
        raise SystemExit(f"No index at {index_path}. Run scripts/ingest_filings.py first.")

    retriever = HybridRetriever(InMemoryBM25Index.load(index_path))
    golden = load_golden(args.golden)

    print("\nRetrieval eval (bm25-baseline):")
    for key, value in run_retrieval_eval(retriever, golden).as_row("bm25-baseline").items():
        print(f"  {key:>10}: {value}")

    # Add {"colpali-visual": HybridRetriever(...)} here once wired — this becomes
    # the "visual vs. text RAG" table that headlines the write-up.
    print("\nA/B comparison:")
    for row in compare_ab({"bm25-baseline": retriever}, golden):
        print(" ", row)


if __name__ == "__main__":
    main()

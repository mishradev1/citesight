"""Retrieval eval + the A/B comparison that is the portfolio's headline artifact."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from citesight.evaluation import metrics as M
from citesight.evaluation.datasets import GoldenExample
from citesight.retrieval.hybrid import HybridRetriever


@dataclass
class EvalReport:
    n: int
    recall_at_5: float
    mrr: float
    ndcg_at_10: float
    hit_rate_at_5: float

    def as_row(self, system: str) -> dict:
        return {
            "system": system,
            "n": self.n,
            "recall@5": round(self.recall_at_5, 3),
            "mrr": round(self.mrr, 3),
            "ndcg@10": round(self.ndcg_at_10, 3),
            "hit@5": round(self.hit_rate_at_5, 3),
        }


def run_retrieval_eval(
    retriever: HybridRetriever, golden: list[GoldenExample], k: int = 10
) -> EvalReport:
    recalls, mrrs, ndcgs, hits = [], [], [], []
    for ex in golden:
        ranked = [h.record.record_id for h in retriever.retrieve(ex.question, k=k)]
        recalls.append(M.recall_at_k(ranked, ex.relevant_record_ids, 5))
        mrrs.append(M.mrr(ranked, ex.relevant_record_ids))
        ndcgs.append(M.ndcg_at_k(ranked, ex.relevant_record_ids, 10))
        hits.append(M.hit_rate(ranked, ex.relevant_record_ids, 5))
    return EvalReport(
        n=len(golden),
        recall_at_5=mean(recalls or [0.0]),
        mrr=mean(mrrs or [0.0]),
        ndcg_at_10=mean(ndcgs or [0.0]),
        hit_rate_at_5=mean(hits or [0.0]),
    )


def compare_ab(systems: dict[str, HybridRetriever], golden: list[GoldenExample]) -> list[dict]:
    """Run every system over the SAME queries. Add a ColPali-backed retriever as a
    second entry to produce the "visual vs. text RAG" table that headlines the repo."""
    return [run_retrieval_eval(retriever, golden).as_row(name) for name, retriever in systems.items()]

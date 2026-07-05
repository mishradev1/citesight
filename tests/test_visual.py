import numpy as np

from citesight.indexing.stores import InMemoryBM25Index, PageRecord, RetrievalHit
from citesight.indexing.visual_store import InMemoryVisualIndex, max_sim
from citesight.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion


def _rec(rid: str, text: str = "") -> PageRecord:
    return PageRecord(
        record_id=rid, doc_id="d", page_no=int(rid.rsplit("p", 1)[-1]),
        form="10-K", source_url="u", text=text,
    )


def test_max_sim_prefers_aligned_vectors():
    query = np.array([[1.0, 0.0]])
    aligned = np.array([[1.0, 0.0], [0.0, 1.0]])
    orthogonal = np.array([[0.0, 1.0]])
    assert max_sim(query, aligned) > max_sim(query, orthogonal)
    assert max_sim(np.empty((0, 2)), aligned) == 0.0


def test_inmemory_visual_index_ranks_by_maxsim():
    index = InMemoryVisualIndex()
    index.add([_rec("d:p1"), _rec("d:p2")], [np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])])
    hits = index.search(np.array([[0.9, 0.1]]), k=2)
    assert [h.record.record_id for h in hits] == ["d:p1", "d:p2"]


def test_rrf_rewards_agreement_across_rankings():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "c"]])
    assert fused["a"] > fused["c"] and fused["b"] > fused["c"]


class _StubVisualRetriever:
    def __init__(self, hits: list[RetrievalHit]) -> None:
        self._hits = hits

    def retrieve(self, query: str, k: int = 8) -> list[RetrievalHit]:
        return self._hits[:k]


def test_hybrid_fuses_text_and_visual_rankings():
    text = InMemoryBM25Index()
    text.add([_rec("d:p1", "total net sales revenue"), _rec("d:p2", "risk factors")])
    visual = _StubVisualRetriever([RetrievalHit(_rec("d:p2"), 9.0), RetrievalHit(_rec("d:p1"), 1.0)])

    hybrid = HybridRetriever(text, visual_retriever=visual)
    hits = hybrid.retrieve("net sales", k=2)

    # both sources' candidates survive fusion, and results carry fused (RRF) scores
    assert {h.record.record_id for h in hits} == {"d:p1", "d:p2"}
    assert all(0.0 < h.score < 1.0 for h in hits)

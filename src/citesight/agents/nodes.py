"""LangGraph node functions: plan -> retrieve -> synthesize -> verify.

Runs end-to-end with no API key (stub synthesis) so the graph is demonstrable offline.
Set a provider key (default: CITESIGHT_GOOGLE_API_KEY for Gemini) for real synthesis.
"""

from __future__ import annotations

from citesight.agents.state import Citation, GraphState
from citesight.config import get_settings
from citesight.evaluation.judge import LLMJudge
from citesight.llm import get_llm_client
from citesight.logging import get_logger
from citesight.retrieval.hybrid import HybridRetriever

log = get_logger(__name__)

_SYNTH_SYSTEM = (
    "You are a financial-filings analyst. Answer ONLY from the provided page "
    "excerpts. Cite each page you use inline as [<doc_id> p.<N>]. If the excerpts "
    "do not contain the answer, say so plainly. Never invent figures."
)


def make_nodes(retriever: HybridRetriever) -> dict:
    settings = get_settings()
    cache: dict = {}

    def _client():
        # Built once per graph, lazily, so provider SDKs load only when needed.
        return cache.setdefault("llm", get_llm_client(settings, settings.synth_model))

    def _judge() -> LLMJudge:
        return cache.setdefault("judge", LLMJudge(settings))

    def plan(state: GraphState) -> GraphState:
        # Baseline: pass-through. Upgrade: LLM query decomposition / routing.
        return {
            "plan": state["question"],
            "attempts": state.get("attempts", 0),
            "k": state.get("k", settings.top_k),
        }

    def retrieve(state: GraphState) -> GraphState:
        hits = retriever.retrieve(state["question"], k=state.get("k", settings.top_k))
        return {"hits": hits}

    def synthesize(state: GraphState) -> GraphState:
        hits = state.get("hits", [])
        context = "\n\n".join(
            f"[{h.record.doc_id} p.{h.record.page_no}]\n{h.record.text[:1200]}" for h in hits
        )
        citations: list[Citation] = [
            {"doc_id": h.record.doc_id, "page_no": h.record.page_no, "source_url": h.record.source_url}
            for h in hits[:3]
        ]
        user = f"Question: {state['question']}\n\nPage excerpts:\n{context}"
        answer = _client().complete(_SYNTH_SYSTEM, user)
        return {"answer": answer, "citations": citations}

    def verify(state: GraphState) -> GraphState:
        answer = state.get("answer", "")
        hits = state.get("hits", [])
        attempts = state.get("attempts", 0) + 1
        wider_k = state.get("k", settings.top_k) * 2  # widen on the self-correct retry

        if not settings.has_llm:
            # Offline stub: accept so the graph doesn't loop pointlessly.
            return {"verified": True, "attempts": attempts, "groundedness": 1.0,
                    "verify_reason": "stub (no LLM configured)", "k": wider_k}

        context = "\n\n".join(
            f"[{h.record.doc_id} p.{h.record.page_no}] {h.record.text[:800]}" for h in hits
        )
        verdict = _judge().grounded(state["question"], answer, context)
        log.info("verifier: grounded=%s score=%.2f", verdict.grounded, verdict.score)
        return {"verified": verdict.grounded, "attempts": attempts,
                "groundedness": verdict.score, "verify_reason": verdict.reason, "k": wider_k}

    return {"plan": plan, "retrieve": retrieve, "synthesize": synthesize, "verify": verify}

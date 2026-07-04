"""LangGraph node functions: plan -> retrieve -> synthesize -> verify.

Runs end-to-end with no API key (stub synthesis) so the graph is demonstrable
offline. Set CITESIGHT_ANTHROPIC_API_KEY for real Claude synthesis.
"""

from __future__ import annotations

from citesight.agents.state import Citation, GraphState
from citesight.config import get_settings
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

        if not settings.has_llm:
            top = hits[0].record.text[:300] if hits else "no results"
            answer = (
                "(stub answer — set CITESIGHT_ANTHROPIC_API_KEY for real synthesis) "
                f"Top passage for {state['question']!r}: {top}"
            )
            return {"answer": answer, "citations": citations}

        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        message = client.messages.create(
            model=settings.synth_model,
            max_tokens=1024,
            system=_SYNTH_SYSTEM,
            messages=[
                {"role": "user", "content": f"Question: {state['question']}\n\nPage excerpts:\n{context}"}
            ],
        )
        answer = "".join(block.text for block in message.content if block.type == "text")
        return {"answer": answer, "citations": citations}

    def verify(state: GraphState) -> GraphState:
        # Groundedness heuristic: the answer must reference a retrieved page.
        # TODO(verifier): replace with an LLM-judge groundedness score (judge_model).
        answer = state.get("answer", "")
        hits = state.get("hits", [])
        grounded = (not settings.has_llm) or any(f"p.{h.record.page_no}" in answer for h in hits)
        return {
            "verified": bool(grounded),
            "attempts": state.get("attempts", 0) + 1,
            "k": state.get("k", settings.top_k) * 2,  # widen on the self-correct retry
        }

    return {"plan": plan, "retrieve": retrieve, "synthesize": synthesize, "verify": verify}

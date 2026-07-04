"""Compile the CiteSight LangGraph state machine.

    plan -> retrieve -> synthesize -> verify --(grounded / out of attempts)--> END
                              ^-----------------(re-retrieve, wider k)---------|
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from citesight.agents.nodes import make_nodes
from citesight.agents.state import GraphState
from citesight.config import get_settings
from citesight.retrieval.hybrid import HybridRetriever


def build_graph(retriever: HybridRetriever):
    settings = get_settings()
    nodes = make_nodes(retriever)

    graph = StateGraph(GraphState)
    graph.add_node("plan", nodes["plan"])
    graph.add_node("retrieve", nodes["retrieve"])
    graph.add_node("synthesize", nodes["synthesize"])
    graph.add_node("verify", nodes["verify"])

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", "verify")

    def route(state: GraphState) -> str:
        if state.get("verified") or state.get("attempts", 0) >= settings.max_verify_attempts:
            return "end"
        return "retrieve"  # self-correct

    graph.add_conditional_edges("verify", route, {"retrieve": "retrieve", "end": END})
    return graph.compile()

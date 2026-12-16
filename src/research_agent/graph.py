"""LangGraph StateGraph assembly for the multi-agent research workflow."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from research_agent.nodes import (
    create_nodes,
    fan_out_initial_search,
    route_after_critic,
    route_after_human,
)
from research_agent.search import SearchBackend
from research_agent.state import ResearchState


def build_research_graph(
    *,
    search_backend: SearchBackend,
    checkpointer: BaseCheckpointSaver,
    fast_model: str = "gpt-4o-mini",
    strong_model: str = "gpt-4o",
):
    """Compile the cyclic research StateGraph with fan-out/fan-in and HITL interrupts."""
    nodes = create_nodes(
        search_backend=search_backend,
        fast_model=fast_model,
        strong_model=strong_model,
    )

    builder = StateGraph(ResearchState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", fan_out_initial_search, ["searcher"])
    builder.add_edge("searcher", "summarizer")
    builder.add_edge("summarizer", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        ["searcher", "summarizer", "human_review"],
    )
    builder.add_conditional_edges(
        "human_review",
        route_after_human,
        ["searcher", "summarizer", END],
    )

    return builder.compile(checkpointer=checkpointer)

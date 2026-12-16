"""Unit tests for state reducers, citation checks, split Critic routing, and loop caps."""

from __future__ import annotations

from langgraph.types import Send

from research_agent.nodes import find_invalid_citations, route_after_critic, route_after_human
from research_agent.schemas import SearchResult
from research_agent.state import make_initial_state, merge_search_results


def test_merge_search_results_deduplicates_and_assigns_stable_ids() -> None:
    first = SearchResult(
        source_id="PENDING",
        query="q1",
        title="Doc A",
        url="https://example.org/a",
        claim="Latency dropped 40% with bounded retries.",
        verbatim_quote="Latency dropped 40%.",
    )
    duplicate = SearchResult(
        source_id="PENDING",
        query="q2",
        title="Doc A",
        url="HTTPS://EXAMPLE.ORG/A ",
        claim="Latency dropped 40% with bounded retries.",
        verbatim_quote="Latency dropped 40%.",
    )
    second = SearchResult(
        source_id="PENDING",
        query="q2",
        title="Doc B",
        url="https://example.org/b",
        claim="Citation drift rises past 12K tokens.",
        verbatim_quote="Citation drift rises.",
    )

    merged = merge_search_results([], [first, duplicate, second])
    assert len(merged) == 2
    assert [r.source_id for r in merged] == ["S1", "S2"]


def test_find_invalid_citations_catches_hallucinated_ids() -> None:
    evidence = [
        SearchResult(
            source_id="S1",
            query="q",
            title="Doc",
            url="https://example.org/1",
            claim="Fact 1",
            verbatim_quote="Quote 1",
        )
    ]
    invalid = find_invalid_citations("Claim A [S1] and Claim B [S2][S9].", evidence)
    assert invalid == ["S2", "S9"]


def test_split_critic_routing_missing_evidence_fans_out_to_searcher() -> None:
    state = make_initial_state("Enterprise RAG", max_revisions=3)
    state["critic_passed"] = False
    state["revision_count"] = 1
    state["failure_reason"] = "missing_evidence"
    state["follow_up_queries"] = ["RAG latency benchmarks", "pgvector scaling limits"]
    state["critique_feedback"] = "Missing latency numbers."

    route = route_after_critic(state)
    assert isinstance(route, list)
    assert len(route) == 2
    assert all(isinstance(s, Send) and s.node == "searcher" for s in route)


def test_split_critic_routing_synthesis_goes_to_summarizer() -> None:
    state = make_initial_state("Enterprise RAG", max_revisions=3)
    state["critic_passed"] = False
    state["revision_count"] = 2
    state["failure_reason"] = "synthesis_or_structure"

    assert route_after_critic(state) == "summarizer"


def test_hard_loop_cap_exits_to_human_review_at_max_revisions() -> None:
    state = make_initial_state("Enterprise RAG", max_revisions=3)
    state["critic_passed"] = False
    state["revision_count"] = 3
    state["failure_reason"] = "missing_evidence"
    state["follow_up_queries"] = ["should not run"]

    assert route_after_critic(state) == "human_review"


def test_route_after_human_approved_ends_graph() -> None:
    state = make_initial_state("Enterprise RAG")
    state["human_approved"] = True
    assert route_after_human(state) == "__end__"

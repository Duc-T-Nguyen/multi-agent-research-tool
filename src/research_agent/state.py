"""Typed shared graph state and parallel fan-in reducers."""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from research_agent.schemas import DraftSummary, FailureReason, SearchResult


def merge_search_results(
    existing: list[SearchResult],
    incoming: list[SearchResult],
) -> list[SearchResult]:
    """
    Deduplicating merge reducer for parallel Searcher branches and revision loops.
    Deduplicates by (canonical URL, claim fingerprint) and assigns stable S1..SN IDs.
    """
    merged: list[SearchResult] = list(existing)
    seen: set[tuple[str, str]] = {
        (item.url.strip().lower(), item.claim.strip().lower()[:120])
        for item in merged
    }

    for item in incoming:
        key = (item.url.strip().lower(), item.claim.strip().lower()[:120])
        if key in seen:
            continue
        seen.add(key)
        next_id = f"S{len(merged) + 1}"
        merged.append(item.model_copy(update={"source_id": next_id}))

    return merged


class ResearchState(TypedDict):
    topic: str
    research_questions: list[str]
    search_results: Annotated[list[SearchResult], merge_search_results]
    summaries: Annotated[list[DraftSummary], operator.add]
    critique_feedback: Optional[str]
    failure_reason: Optional[FailureReason]
    critic_passed: bool
    follow_up_queries: list[str]
    revision_count: int
    max_revisions: int
    human_approved: bool
    human_feedback: Optional[str]
    final_report: Optional[str]


class SearchWorkerInput(TypedDict):
    """Private input payload dispatched to each parallel Searcher via Send()."""

    topic: str
    query: str
    focus_notes: Optional[str]


def make_initial_state(topic: str, *, max_revisions: int = 3) -> ResearchState:
    """Create a clean initial ResearchState for a new research thread."""
    return {
        "topic": topic,
        "research_questions": [],
        "search_results": [],
        "summaries": [],
        "critique_feedback": None,
        "failure_reason": None,
        "critic_passed": False,
        "follow_up_queries": [],
        "revision_count": 0,
        "max_revisions": max_revisions,
        "human_approved": False,
        "human_feedback": None,
        "final_report": None,
    }

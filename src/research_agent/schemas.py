"""Pydantic schemas for OpenAI structured outputs and domain entities."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

FailureReason = Literal["missing_evidence", "synthesis_or_structure"]


class RawDocument(BaseModel):
    title: str
    url: str
    snippet: str
    published_at: Optional[str] = None


class ResearchPlan(BaseModel):
    research_questions: list[str] = Field(
        description="3 to 5 distinct, non-overlapping sub-queries to investigate the topic."
    )


class SearchResult(BaseModel):
    source_id: str = Field(description="Stable citation key assigned during merge, e.g., S1.")
    query: str = Field(description="Sub-query that retrieved this finding.")
    title: str = Field(description="Document or source title.")
    url: str = Field(description="Canonical source URL or internal document URI.")
    claim: str = Field(description="Concise factual finding grounded strictly in the source.")
    verbatim_quote: str = Field(description="Short verbatim excerpt supporting the claim.")


class ExtractedFindingItem(BaseModel):
    title: str
    url: str
    claim: str
    verbatim_quote: str


class ExtractedFindings(BaseModel):
    findings: list[ExtractedFindingItem] = Field(
        description="Structured factual findings extracted strictly from the provided documents."
    )


class DraftSummary(BaseModel):
    version: int
    title: str
    body_markdown: str
    cited_source_ids: list[str]


class DraftReport(BaseModel):
    title: str = Field(description="Clear report title.")
    body_markdown: str = Field(
        description="Well-structured markdown report with inline citations like [S1], [S2]."
    )
    cited_source_ids: list[str] = Field(
        description="List of source_ids (e.g., ['S1', 'S2']) referenced in body_markdown."
    )


class CriticVerdict(BaseModel):
    passed: bool = Field(
        description="True only if factually grounded, complete, and well-structured."
    )
    failure_reason: Optional[FailureReason] = Field(
        description=(
            "Null if passed is True. Otherwise 'missing_evidence' if facts/citations/sources "
            "are missing or ungrounded, or 'synthesis_or_structure' if evidence is sufficient "
            "but clarity, organization, or formatting needs work."
        )
    )
    completeness_score: int = Field(description="1 to 5 score for topic coverage.")
    grounding_score: int = Field(description="1 to 5 score for factual/citation fidelity.")
    clarity_score: int = Field(description="1 to 5 score for structure and readability.")
    feedback: str = Field(description="Specific, actionable revision instructions.")
    follow_up_queries: list[str] = Field(
        description=(
            "2 to 3 targeted search queries if failure_reason is 'missing_evidence'; "
            "otherwise an empty list."
        )
    )

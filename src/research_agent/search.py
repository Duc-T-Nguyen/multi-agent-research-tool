"""Modular search and retrieval backends."""

from __future__ import annotations

import re
from typing import Any, Protocol

from research_agent.schemas import RawDocument


class SearchBackend(Protocol):
    """Protocol for pluggable web search or vector store retrieval."""

    def search(self, query: str, max_results: int = 4) -> list[RawDocument]: ...


class MockSearchBackend:
    """Deterministic local backend so the graph runs without external search API keys."""

    def search(self, query: str, max_results: int = 4) -> list[RawDocument]:
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:40]
        docs = [
            RawDocument(
                title=f"Technical Overview: {query}",
                url=f"https://docs.example.org/articles/{slug}-1",
                snippet=(
                    f"Empirical study on '{query}' reporting 35-48% latency reduction "
                    "when combining structured routing with bounded retry loops."
                ),
                published_at="2026-04-12",
            ),
            RawDocument(
                title=f"Production Benchmarks for {query}",
                url=f"https://benchmarks.example.org/{slug}-2",
                snippet=(
                    f"Evaluation of '{query}' highlights citation drift as the primary "
                    "failure mode above 12K context tokens unless source IDs are validated."
                ),
                published_at="2026-08-03",
            ),
        ]
        return docs[:max_results]


class VectorStoreSearchBackend:
    """Adapter for any LangChain BaseRetriever (pgvector, Qdrant, Chroma, etc.)."""

    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever

    def search(self, query: str, max_results: int = 4) -> list[RawDocument]:
        docs = self._retriever.invoke(query)[:max_results]
        return [
            RawDocument(
                title=d.metadata.get("title", "Internal Knowledge Base"),
                url=d.metadata.get("source", f"kb://{d.metadata.get('id', 'unknown')}"),
                snippet=d.page_content[:1200],
                published_at=d.metadata.get("published_at"),
            )
            for d in docs
        ]

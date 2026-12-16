"""CLI entrypoint for running and resuming the Multi-Agent Research System."""

from __future__ import annotations

import argparse
import uuid

from langgraph.types import Command

from research_agent.config import Settings
from research_agent.graph import build_research_graph
from research_agent.persistence import get_checkpointer
from research_agent.search import MockSearchBackend
from research_agent.state import make_initial_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph Multi-Agent Research System.")
    parser.add_argument(
        "topic",
        nargs="?",
        default="Production multi-agent architectures for enterprise RAG",
        help="Research topic to investigate.",
    )
    parser.add_argument(
        "--thread-id",
        default=f"research-{uuid.uuid4().hex[:8]}",
        help="Checkpoint thread ID for persistence and pause/resume.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve at the HITL gate (useful for non-interactive demos).",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    config = {
        "configurable": {"thread_id": args.thread_id},
        "max_concurrency": settings.max_concurrency,
        "recursion_limit": settings.recursion_limit,
    }

    with get_checkpointer(settings) as checkpointer:
        graph = build_research_graph(
            search_backend=MockSearchBackend(),
            checkpointer=checkpointer,
            fast_model=settings.fast_model,
            strong_model=settings.strong_model,
        )

        print(f"Starting research thread: {args.thread_id}")
        result = graph.invoke(
            make_initial_state(args.topic, max_revisions=settings.max_revisions),
            config=config,
        )

        while "__interrupt__" in result:
            snapshot = graph.get_state(config)
            print(
                f"\n--- HITL Review Gate (revisions={snapshot.values['revision_count']}/"
                f"{snapshot.values['max_revisions']}, "
                f"sources={len(snapshot.values['search_results'])}) ---"
            )
            latest = snapshot.values["summaries"][-1]
            print(latest.body_markdown)

            if args.auto_approve:
                resume_payload = {"action": "approve"}
            else:
                choice = input("\nAction [approve / revise]: ").strip().lower()
                if choice == "revise":
                    reason = (
                        input("Failure reason [missing_evidence / synthesis_or_structure]: ")
                        .strip()
                        or "synthesis_or_structure"
                    )
                    feedback = input("Revision feedback: ").strip()
                    queries = []
                    if reason == "missing_evidence":
                        raw_q = input("Follow-up queries (comma-separated): ").strip()
                        queries = [q.strip() for q in raw_q.split(",") if q.strip()]
                    resume_payload = {
                        "action": "revise",
                        "failure_reason": reason,
                        "feedback": feedback,
                        "follow_up_queries": queries,
                    }
                else:
                    resume_payload = {"action": "approve"}

            result = graph.invoke(Command(resume=resume_payload), config=config)

        print("\n=== FINAL APPROVED REPORT ===\n")
        print(result["final_report"])


if __name__ == "__main__":
    main()

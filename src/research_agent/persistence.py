"""Checkpointer factory supporting SQLite (dev) and Postgres (prod)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.config import Settings


@contextmanager
def get_checkpointer(settings: Settings | None = None) -> Iterator[BaseCheckpointSaver]:
    """
    Yield a durable LangGraph checkpointer.
    Uses PostgresSaver when DATABASE_URL is configured; otherwise SqliteSaver.
    """
    cfg = settings or Settings.from_env()

    if cfg.database_url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        with ConnectionPool(
            conninfo=cfg.database_url,
            max_size=20,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        ) as pool:
            saver = PostgresSaver(pool)
            saver.setup()
            yield saver
    else:
        db_path = Path(cfg.sqlite_checkpoint_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(db_path)) as saver:
            yield saver

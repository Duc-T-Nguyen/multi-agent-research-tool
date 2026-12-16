"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    fast_model: str = "gpt-4o-mini"
    strong_model: str = "gpt-4o"
    max_revisions: int = 3
    max_concurrency: int = 4
    recursion_limit: int = 25
    sqlite_checkpoint_path: str = "data/research_checkpoints.db"
    database_url: Optional[str] = None

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        return cls(
            fast_model=os.getenv("FAST_MODEL", "gpt-4o-mini"),
            strong_model=os.getenv("STRONG_MODEL", "gpt-4o"),
            max_revisions=int(os.getenv("MAX_REVISIONS", "3")),
            max_concurrency=int(os.getenv("MAX_CONCURRENCY", "4")),
            recursion_limit=int(os.getenv("RECURSION_LIMIT", "25")),
            sqlite_checkpoint_path=os.getenv(
                "SQLITE_CHECKPOINT_PATH", "data/research_checkpoints.db"
            ),
            database_url=os.getenv("DATABASE_URL") or None,
        )

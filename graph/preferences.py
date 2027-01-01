"""Persistent preference store backed by LangGraph's BaseStore / AsyncSqliteStore (D-111).

CONCEPT: long-term-memory. Preferences live outside any run thread under
namespace ("preferences",) and key "default" (DATABASE_SCHEMA.md) so report
formatting and trusted/blocked domains survive across runs and process restarts.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import AsyncSqliteStore

from graph.state import Preferences
from settings import settings

PREFERENCES_NAMESPACE = ("preferences",)
DEFAULT_USER_KEY = "default"
SQLITE_BUSY_TIMEOUT_MS = 5000


class PreferenceStore:
    """Load and save long-term user preferences on a LangGraph BaseStore."""

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    async def load(self, user_id: str = DEFAULT_USER_KEY) -> Preferences:
        """Return the stored Preferences for user_id, or empty defaults when unset."""
        item = await self.store.aget(PREFERENCES_NAMESPACE, user_id)
        if item is None:
            return Preferences()
        return Preferences.model_validate(item.value)

    async def save(
        self, preferences: Preferences, user_id: str = DEFAULT_USER_KEY
    ) -> Preferences:
        """Persist validated preferences with a UTC ISO-8601 updated_at timestamp."""
        validated = Preferences.model_validate(preferences.model_dump())
        stamped = validated.model_copy(
            update={"updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
        )
        await self.store.aput(PREFERENCES_NAMESPACE, user_id, stamped.model_dump())
        return stamped


@asynccontextmanager
async def open_preference_store(
    db_path: Path | None = None,
) -> AsyncIterator[PreferenceStore]:
    """Open AsyncSqliteStore with WAL mode, run setup(), and yield PreferenceStore."""
    resolved_path = Path(db_path) if db_path is not None else settings.store_db_path
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(resolved_path, isolation_level=None) as conn:
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
        store = AsyncSqliteStore(conn)
        await store.setup()
        yield PreferenceStore(store)

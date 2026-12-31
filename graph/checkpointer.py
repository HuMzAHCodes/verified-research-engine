"""SQLite checkpointer lifecycle for durable graph state and recovery (D-101).

CONCEPT: checkpointing-and-recovery (D-2, D-101 to D-103). Wraps LangGraph's
AsyncSqliteSaver with directory creation, SQLite WAL mode, busy timeout, and
one-time table setup so interrupted or crashed runs resume across restarts.

Application code never queries the checkpointer's SQLite tables directly:
state is read and deleted only through the compiled graph or checkpointer APIs.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from settings import settings

SQLITE_BUSY_TIMEOUT_MS = 5000

# Domain Pydantic models stored inside RunState and serialized across restarts.
# Explicitly allowlisting them prevents LangGraph JsonPlusSerializer warnings
# and future strict-msgpack blocks without allowing arbitrary classes.
ALLOWED_CHECKPOINT_MODELS = (
    ("graph.document_store", "RetrievedChunk"),
    ("graph.state", "Approval"),
    ("graph.state", "ClaimVerdict"),
    ("graph.state", "Conflict"),
    ("graph.state", "Finding"),
    ("graph.state", "Preferences"),
    ("graph.state", "Section"),
    ("graph.state", "SubQuestion"),
    ("graph.self_rag.state", "SelfRagResult"),
)


@asynccontextmanager
async def open_checkpointer(
    db_path: Path | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open the SQLite checkpointer with WAL mode and ensure its schema exists."""
    resolved_path = Path(db_path) if db_path is not None else settings.checkpoint_db_path
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODELS)
    async with aiosqlite.connect(resolved_path) as conn:
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
        checkpointer = AsyncSqliteSaver(conn, serde=serde)
        await checkpointer.setup()
        yield checkpointer

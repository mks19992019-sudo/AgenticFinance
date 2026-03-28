from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from config import CHECKPOINT_DB_PATH
from sqlite_inmemory_saver import PersistentInMemorySaver

try:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
except ImportError:
    AsyncSqliteSaver = None


@asynccontextmanager
async def get_checkpointer():
    Path(CHECKPOINT_DB_PATH).parent.mkdir(parents=True, exist_ok=True)

    if AsyncSqliteSaver is None:
        async with PersistentInMemorySaver(CHECKPOINT_DB_PATH) as saver:
            yield saver
        return

    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB_PATH) as saver:
        yield saver


async def delete_thread(checkpointer, thread_id: str) -> bool:
    delete_method = getattr(checkpointer, "adelete_thread", None)
    if callable(delete_method):
        await delete_method(thread_id)
        return True
    return False

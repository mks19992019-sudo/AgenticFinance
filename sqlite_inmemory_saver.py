from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.base import SerializerProtocol


class PersistentInMemorySaver(InMemorySaver):
    """Persist LangGraph's in-memory saver state into a local SQLite file."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS langgraph_checkpointer_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                payload BLOB NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        super().__init__(serde=serde)
        self._restore_state()

    def _restore_state(self) -> None:
        row = self._conn.execute(
            "SELECT payload FROM langgraph_checkpointer_state WHERE id = 1"
        ).fetchone()
        if row is None:
            return

        payload = pickle.loads(row[0])

        storage: dict[str, dict[str, dict[str, Any]]] = payload.get("storage", {})
        for thread_id, namespaces in storage.items():
            self.storage[thread_id].update(
                {
                    checkpoint_ns: dict(checkpoints)
                    for checkpoint_ns, checkpoints in namespaces.items()
                }
            )

        self.writes.update(
            {
                tuple(key): dict(value)
                for key, value in payload.get("writes", {}).items()
            }
        )
        self.blobs.update(dict(payload.get("blobs", {})))

    def _snapshot(self) -> dict[str, Any]:
        return {
            "storage": {
                thread_id: {
                    checkpoint_ns: dict(checkpoints)
                    for checkpoint_ns, checkpoints in namespaces.items()
                }
                for thread_id, namespaces in self.storage.items()
            },
            "writes": {key: dict(value) for key, value in self.writes.items()},
            "blobs": dict(self.blobs),
        }

    def _persist_state(self) -> None:
        payload = sqlite3.Binary(
            pickle.dumps(self._snapshot(), protocol=pickle.HIGHEST_PROTOCOL)
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO langgraph_checkpointer_state (id, payload)
                VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (payload,),
            )

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is None:
                return
            self._conn.close()
            self._conn = None

    def __exit__(self, exc_type, exc_value, traceback) -> bool | None:
        result = super().__exit__(exc_type, exc_value, traceback)
        self.close()
        return result

    async def __aexit__(self, exc_type, exc_value, traceback) -> bool | None:
        result = await super().__aexit__(exc_type, exc_value, traceback)
        self.close()
        return result

    def get_tuple(self, config):
        with self._lock:
            return super().get_tuple(config)

    def list(self, config, *, filter=None, before=None, limit=None):
        with self._lock:
            items = list(
                super().list(config, filter=filter, before=before, limit=limit)
            )
        for item in items:
            yield item

    def put(self, config, checkpoint, metadata, new_versions):
        with self._lock:
            result = super().put(config, checkpoint, metadata, new_versions)
            self._persist_state()
            return result

    def put_writes(self, config, writes, task_id, task_path=""):
        with self._lock:
            super().put_writes(config, writes, task_id, task_path)
            self._persist_state()

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            super().delete_thread(thread_id)
            self._persist_state()

"""Durable SQLite checkpoints usable from an async graph.

Why not the upstream async saver: `langgraph.checkpoint.sqlite.SqliteSaver`
deliberately raises NotImplementedError on its async checkpoint methods, while
`langgraph.checkpoint.sqlite.aio.AsyncSqliteSaver` binds one aiosqlite connection
to a single event loop. This project drives the same compiled graph from the CLI,
from the scheduler loop, and from FastAPI request handlers, so the sync saver -
which already serialises every access through its own lock - is bridged to the
async checkpoint API with worker threads instead.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver


class ThreadedSqliteSaver(SqliteSaver):
    """Sync SqliteSaver exposed through the async checkpoint interface."""

    async def aget_tuple(self, config: Any) -> Any:
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config: Any, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = "") -> Any:
        return await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def alist(
        self,
        config: Any,
        *,
        filter: dict[str, Any] | None = None,
        before: Any = None,
        limit: int | None = None,
    ) -> AsyncIterator[Any]:
        rows = await asyncio.to_thread(lambda: list(self.list(config, filter=filter, before=before, limit=limit)))
        for row in rows:
            yield row

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    async def aget_delta_channel_history(self, *, config: Any, channels: Sequence[str]) -> Any:
        return await asyncio.to_thread(self.get_delta_channel_history, config=config, channels=channels)

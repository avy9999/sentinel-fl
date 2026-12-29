import asyncio
import json
from typing import AsyncGenerator


class EventStream:
    def __init__(self) -> None:
        self.subscribers: set[asyncio.Queue] = set()

    async def subscribe(self) -> AsyncGenerator[dict, None]:
        queue: asyncio.Queue = asyncio.Queue()
        self.subscribers.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self.subscribers.discard(queue)

    async def publish(self, event: dict) -> None:
        for queue in list(self.subscribers):
            await queue.put(event)


event_stream = EventStream()

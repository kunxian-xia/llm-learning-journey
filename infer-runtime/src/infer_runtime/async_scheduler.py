"""Service-facing asyncio API for the batched inference scheduler."""

import asyncio
from collections.abc import AsyncIterator, Iterable
from typing import Protocol

from .scheduler import Scheduler
from .types import Event, FinishedEvent, FinishReason, ReadyBatch, RequestId, RunnerOutput, TokenizedRequest

RequestStream = AsyncIterator[Event]


class BatchRunner(Protocol):
    def run(self, batch: ReadyBatch) -> RunnerOutput: ...


async def _stream(queue: asyncio.Queue[Event]) -> RequestStream:
    while True:
        event = await queue.get()
        yield event
        if isinstance(event, FinishedEvent):
            return


class AsyncScheduler:
    """Own the scheduler core on one event loop and stream events per request."""

    def __init__(self, scheduler: Scheduler, runner: BatchRunner) -> None:
        self._scheduler = scheduler
        self._runner = runner
        self._streams: dict[RequestId, asyncio.Queue[Event]] = {}
        self._wakeup = asyncio.Event()
        self._stopped = asyncio.Event()
        self._running = False
        self._closed = False

    async def submit(self, request: TokenizedRequest) -> RequestStream:
        """Queue a request and return its single-consumer stream."""
        if self._closed:
            raise RuntimeError("scheduler is closed")
        self._scheduler.add_request(request)
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._streams[request.request_id] = queue
        self._wakeup.set()
        return _stream(queue)

    async def cancel(self, request_id: RequestId) -> None:
        """Cancel a request, deferring KV release if its batch is in flight."""
        self._publish(self._scheduler.cancel(request_id))
        self._wakeup.set()

    async def run(self) -> None:
        """Drive the scheduler until closed, awaiting one batch at a time."""
        if self._running or self._closed:
            raise RuntimeError("scheduler is already running or closed")
        self._running = True
        reason: FinishReason = "error"
        try:
            while not self._closed:
                self._wakeup.clear()
                result = self._scheduler.schedule()
                self._publish(result.events)
                if result.batch is not None:
                    await self._execute(result.batch)
                elif not result.events:
                    await self._wakeup.wait()
            reason = "cancelled"
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        finally:
            self._closed = True
            try:
                for request_id in tuple(self._streams):
                    self._scheduler.cancel(request_id)
            finally:
                self._publish(FinishedEvent(rid, reason) for rid in tuple(self._streams))
                self._stopped.set()

    async def aclose(self) -> None:
        """Cancel open requests and wait for an in-flight forward to settle."""
        if not self._closed:
            self._closed = True
            for request_id in tuple(self._streams):
                await self.cancel(request_id)
            self._wakeup.set()
        if self._running:
            await self._stopped.wait()

    async def _execute(self, batch: ReadyBatch) -> None:
        worker = asyncio.create_task(asyncio.to_thread(self._runner.run, batch))
        try:
            output = await asyncio.shield(worker)
        except asyncio.CancelledError as error:
            # Cancellation cannot stop a running thread. Wait before releasing its KV.
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:  # noqa: BLE001
                    break
            if not worker.cancelled():
                worker.exception()
            for item in batch.items:
                self._scheduler.cancel(item.request_id)
            self._publish(self._scheduler.fail(batch, error))
            raise
        except Exception as error:  # noqa: BLE001
            self._publish(self._scheduler.fail(batch, error))
        else:
            try:
                events = self._scheduler.complete(batch, output)
            except ValueError as error:
                events = self._scheduler.fail(batch, error)
            self._publish(events)

    def _publish(self, events: Iterable[Event]) -> None:
        for event in events:
            queue = self._streams[event.request_id]
            queue.put_nowait(event)
            if isinstance(event, FinishedEvent):
                del self._streams[event.request_id]

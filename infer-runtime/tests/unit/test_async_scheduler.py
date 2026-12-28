"""Async service tests using the real scheduler and a controlled model runner."""

import asyncio
from threading import Event

import pytest

from infer_runtime import AsyncScheduler, FinishedEvent, ItemOutput, RunnerOutput, Scheduler, TokenEvent
from tests.conftest import make_config, make_kv, make_request


def output_for(batch):
    return RunnerOutput(tuple(
        ItemOutput(item.request_id, 7 if item.sample_next_token else None) for item in batch.items
    ))


class Runner:
    def __init__(self):
        self.batches = []

    def run(self, batch):
        self.batches.append(batch)
        return output_for(batch)


class BlockingRunner(Runner):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.unblock = Event()

    def run(self, batch):
        self.started.set()
        if not self.unblock.wait(timeout=5):
            raise TimeoutError("test runner was not unblocked")
        return super().run(batch)


async def collect(stream):
    return [event async for event in stream]


def test_streams_deliver_per_request_events_in_order():
    async def scenario():
        kv = make_kv()
        runner = Runner()
        scheduler = AsyncScheduler(Scheduler(make_config(), kv), runner)
        a = await scheduler.submit(make_request("a", prompt_length=5, output_length=2))
        b = await scheduler.submit(make_request("b", prompt_length=2, output_length=1))
        with pytest.raises(ValueError, match="duplicate"):
            await scheduler.submit(make_request("a", prompt_length=2, output_length=1))
        worker = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.gather(collect(a), collect(b)) == [
                [TokenEvent("a", 7), TokenEvent("a", 7), FinishedEvent("a", "length")],
                [TokenEvent("b", 7), FinishedEvent("b", "length")],
            ]
            assert len(runner.batches[0].items) == 2
            assert kv.free_blocks == kv.total_blocks
        finally:
            await scheduler.aclose()
            await worker

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_cancel_keeps_in_flight_blocks_until_forward_returns():
    async def scenario():
        kv = make_kv()
        runner = BlockingRunner()
        scheduler = AsyncScheduler(Scheduler(make_config(), kv), runner)
        stream = await scheduler.submit(make_request("a", prompt_length=2, output_length=1))
        worker = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.to_thread(runner.started.wait, 5)
            waiting = await scheduler.submit(make_request("b", prompt_length=2, output_length=1))
            await scheduler.cancel("b")
            assert await collect(waiting) == [FinishedEvent("b", "cancelled")]
            await scheduler.cancel("a")
            assert kv.free_blocks < kv.total_blocks
            runner.unblock.set()
            assert await collect(stream) == [FinishedEvent("a", "cancelled")]
            assert kv.free_blocks == kv.total_blocks
        finally:
            runner.unblock.set()
            await scheduler.aclose()
            await worker

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_shutdown_waits_for_forward_and_finishes_open_streams():
    async def scenario():
        kv = make_kv()
        runner = BlockingRunner()
        scheduler = AsyncScheduler(Scheduler(make_config(), kv), runner)
        running = await scheduler.submit(make_request("a", prompt_length=5, output_length=1))
        worker = asyncio.create_task(scheduler.run())
        assert await asyncio.to_thread(runner.started.wait, 5)
        waiting = await scheduler.submit(make_request("b", prompt_length=2, output_length=1))
        closing = asyncio.create_task(scheduler.aclose())
        try:
            assert await collect(waiting) == [FinishedEvent("b", "cancelled")]
            assert not closing.done()
            assert kv.free_blocks < kv.total_blocks
        finally:
            runner.unblock.set()
            await closing
            await worker
        assert await collect(running) == [FinishedEvent("a", "cancelled")]
        assert kv.free_blocks == kv.total_blocks
        with pytest.raises(RuntimeError, match="closed"):
            await scheduler.submit(make_request("c", prompt_length=2, output_length=1))

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_model_error_releases_capacity_and_allows_new_requests():
    class FailingRunner:
        def run(self, batch):
            if batch.items[0].request_id == "fail":
                raise RuntimeError("forward failed")
            if batch.items[0].request_id == "invalid":
                return RunnerOutput((ItemOutput("invalid", None),))
            return output_for(batch)

    async def scenario():
        kv = make_kv()
        scheduler = AsyncScheduler(Scheduler(make_config(), kv), FailingRunner())
        worker = asyncio.create_task(scheduler.run())
        try:
            for request_id in ("fail", "invalid"):
                stream = await scheduler.submit(make_request(request_id, prompt_length=2, output_length=1))
                assert await collect(stream) == [FinishedEvent(request_id, "error")]
                assert kv.free_blocks == kv.total_blocks
            stream = await scheduler.submit(make_request("ok", prompt_length=2, output_length=1))
            assert await collect(stream) == [TokenEvent("ok", 7), FinishedEvent("ok", "length")]
        finally:
            await scheduler.aclose()
            await worker

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_cancelling_run_does_not_abort_kv_while_worker_is_active():
    async def scenario():
        kv = make_kv()
        runner = BlockingRunner()
        scheduler = AsyncScheduler(Scheduler(make_config(), kv), runner)
        stream = await scheduler.submit(make_request("a", prompt_length=2, output_length=1))
        worker = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.to_thread(runner.started.wait, 5)
            worker.cancel()
            await asyncio.sleep(0)
            assert not worker.done()
            assert kv.free_blocks < kv.total_blocks
        finally:
            runner.unblock.set()
            with pytest.raises(asyncio.CancelledError):
                await worker
        assert await collect(stream) == [FinishedEvent("a", "cancelled")]
        assert kv.free_blocks == kv.total_blocks

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))

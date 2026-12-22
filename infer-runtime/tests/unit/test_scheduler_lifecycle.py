"""Unit tests for the scheduler lifecycle methods around schedule()."""

import pytest

from infer_runtime.paged_kv import PagedKVCacheManager
from infer_runtime.scheduler import Scheduler
from infer_runtime.types import (
    FinishedEvent,
    RunnerOutput,
    SamplingConfig,
    TokenizedRequest,
)
from tests.conftest import make_config, make_kv, make_request


def make_scheduler(
    total_blocks: int = 64, block_size: int = 4, **config_overrides
) -> tuple[Scheduler, PagedKVCacheManager]:
    kv = make_kv(total_blocks=total_blocks, block_size=block_size)
    scheduler = Scheduler(make_config(**config_overrides), kv)
    return scheduler, kv


def test_add_request_rejects_duplicates_in_waiting_and_running() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("r1", prompt_length=2, output_length=1))
    with pytest.raises(ValueError, match="duplicate"):
        scheduler.add_request(make_request("r1", prompt_length=2, output_length=1))

    scheduler.schedule()  # r1 is now running
    with pytest.raises(ValueError, match="duplicate"):
        scheduler.add_request(make_request("r1", prompt_length=2, output_length=1))


def test_add_request_rejects_invalid_requests() -> None:
    scheduler, _ = make_scheduler(max_context_length=8)

    with pytest.raises(ValueError, match="empty prompt"):
        scheduler.add_request(
            TokenizedRequest(
                request_id="e",
                prompt_token_ids=(),
                max_new_tokens=1,
                stop_token_ids=frozenset(),
                sampling=SamplingConfig(),
            )
        )
    with pytest.raises(ValueError, match="max_new_tokens"):
        scheduler.add_request(make_request("z", prompt_length=2, output_length=0))
    with pytest.raises(ValueError, match="model context"):
        scheduler.add_request(make_request("long", prompt_length=8, output_length=1))


def test_add_request_rejects_requests_exceeding_pool() -> None:
    scheduler, _ = make_scheduler(total_blocks=4)  # block_size 4 → pool holds 16 tokens

    with pytest.raises(ValueError, match="pool"):
        scheduler.add_request(make_request("huge", prompt_length=16, output_length=1))
    assert scheduler.waiting == []


def test_scheduler_rejects_invalid_config() -> None:
    kv = make_kv(total_blocks=64)
    with pytest.raises(ValueError, match="max_prefill_chunk_tokens"):
        Scheduler(make_config(max_batch_tokens=4, max_prefill_chunk_tokens=8), kv)
    with pytest.raises(ValueError, match="max_batch_tokens"):
        Scheduler(make_config(max_batch_tokens=0), kv)
    with pytest.raises(ValueError, match="max_batch_seqs"):
        Scheduler(make_config(max_batch_seqs=0), kv)
    with pytest.raises(ValueError, match="max_running_requests"):
        Scheduler(make_config(max_running_requests=0), kv)


def test_cancel_waiting_request_is_immediate() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("a", prompt_length=4, output_length=4))
    scheduler.add_request(make_request("b", prompt_length=2, output_length=1))

    events = scheduler.cancel("b")

    assert events == [FinishedEvent(request_id="b", reason="cancelled")]
    assert [entry.request.request_id for entry in scheduler.waiting] == ["a"]


def test_cancel_unknown_id_raises() -> None:
    scheduler, _ = make_scheduler()
    with pytest.raises(ValueError, match="unknown"):
        scheduler.cancel("missing")


def test_fail_aborts_batch_and_terminates_requests() -> None:
    scheduler, kv = make_scheduler()
    scheduler.add_request(make_request("a", prompt_length=4, output_length=2))
    scheduler.add_request(make_request("b", prompt_length=4, output_length=2))
    result = scheduler.schedule()
    assert result.batch is not None
    batch = result.batch
    assert kv.free_blocks < kv.total_blocks  # the failed batch held blocks

    error = RuntimeError("cuda oom")
    events = scheduler.fail(batch, error)

    assert events == [
        FinishedEvent(request_id="a", reason="error"),
        FinishedEvent(request_id="b", reason="error"),
    ]
    assert scheduler.running == {}
    assert kv.free_blocks == kv.total_blocks  # abort_batch returned the blocks

    result = scheduler.schedule()  # the scheduler is usable again
    assert result.batch is None


def test_complete_rejects_output_that_does_not_match_batch() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("a", prompt_length=2, output_length=1))
    result = scheduler.schedule()
    assert result.batch is not None

    with pytest.raises(ValueError, match="match"):
        scheduler.complete(result.batch, RunnerOutput(items=()))

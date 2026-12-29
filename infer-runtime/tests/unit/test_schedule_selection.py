"""Unit tests for Scheduler.schedule() batch selection policy."""

import pytest

from infer_runtime.paged_kv import PagedKVCacheManager
from infer_runtime.scheduler import Scheduler
from infer_runtime.types import FinishedEvent, ItemOutput, RunnerOutput, SamplingConfig, TokenEvent
from tests.conftest import make_config, make_kv, make_request


def make_scheduler(
    total_blocks: int = 64, block_size: int = 4, **config_overrides
) -> tuple[Scheduler, PagedKVCacheManager]:
    kv = make_kv(total_blocks=total_blocks, block_size=block_size)
    scheduler = Scheduler(make_config(**config_overrides), kv)
    return scheduler, kv


def test_first_batch_is_chunked_prefill_without_sampling() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("r1", prompt_length=12, output_length=1))

    result = scheduler.schedule()

    assert result.batch is not None
    item = result.batch.items[0]
    assert item.request_id == "r1"
    assert item.phase == "prefill"
    assert item.input_ids == (0, 1, 2, 3)
    assert item.context_length_before == 0
    assert item.sample_next_token is False
    assert result.events == ()


def test_max_batch_seqs_respected() -> None:
    scheduler, _ = make_scheduler(max_batch_seqs=2)
    for name in ("a", "b", "c"):
        scheduler.add_request(make_request(name, prompt_length=2, output_length=1))

    result = scheduler.schedule()

    assert result.batch is not None
    assert len(result.batch.items) == 2


def test_schedule_returns_none_when_idle() -> None:
    scheduler, _ = make_scheduler()

    result = scheduler.schedule()

    assert result.batch is None
    assert result.events == ()


def test_schedule_raises_while_batch_in_flight() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("r1", prompt_length=2, output_length=1))

    scheduler.schedule()
    with pytest.raises(RuntimeError, match="in flight"):
        scheduler.schedule()


def test_preemption_rebuilds_history_and_resumes_pending_decode() -> None:
    scheduler, kv = make_scheduler(total_blocks=4, block_size=2, max_prefill_chunk_tokens=2)
    sampling = SamplingConfig(temperature=0.0, seed=17)
    for request_id in ("a", "b"):
        scheduler.add_request(make_request(request_id, prompt_length=2, output_length=4, sampling=sampling))

    def complete(*samples: int | None) -> list:
        assert batch is not None
        return scheduler.complete(
            batch, RunnerOutput(tuple(ItemOutput(item.request_id, token) for item, token in zip(batch.items, samples))),
        )

    for step, tokens in enumerate(((10, 20), (11, 21), (12, 22))):
        batch = scheduler.schedule().batch
        assert batch is not None and [item.request_id for item in batch.items] == ["a", "b"]
        assert all(item.context_length_before == (0 if step == 0 else step + 1) for item in batch.items)
        assert complete(*tokens) == [TokenEvent("a", tokens[0]), TokenEvent("b", tokens[1])]
    assert kv.free_blocks == 0

    batch = scheduler.schedule().batch
    assert batch is not None and [item.request_id for item in batch.items] == ["a"]
    assert [entry.request.request_id for entry in scheduler.waiting] == ["b"]
    assert complete(13) == [TokenEvent("a", 13), FinishedEvent("a", "length")]

    for context, replay in ((0, (0, 1)), (2, (20, 21))):
        batch = scheduler.schedule().batch
        assert batch is not None and len(batch.items) == 1
        item = batch.items[0]
        assert (item.request_id, item.phase, item.context_length_before, item.input_ids) == (
            "b", "prefill", context, replay,
        )
        assert not item.sample_next_token
        assert complete(None) == []

    batch = scheduler.schedule().batch
    assert batch is not None and len(batch.items) == 1
    item = batch.items[0]
    assert (item.request_id, item.phase, item.context_length_before, item.input_ids) == ("b", "decode", 4, (22,))
    assert item.sampling == sampling
    assert complete(23) == [TokenEvent("b", 23), FinishedEvent("b", "length")]
    assert scheduler.schedule().batch is None
    assert kv.free_blocks == kv.total_blocks


def test_stalled_prefill_protects_oldest_request_until_it_finishes() -> None:
    scheduler, kv = make_scheduler(total_blocks=2, block_size=4)
    for request_id in ("a", "b"):
        scheduler.add_request(make_request(request_id, prompt_length=5, output_length=2))

    batch = scheduler.schedule().batch
    assert batch is not None and len(batch.items) == 2
    scheduler.complete(batch, RunnerOutput((ItemOutput("a", None), ItemOutput("b", None))))
    assert kv.free_blocks == 0

    batch = scheduler.schedule().batch
    assert batch is not None and [item.request_id for item in batch.items] == ["a"]
    assert scheduler.complete(batch, RunnerOutput((ItemOutput("a", 10),))) == [TokenEvent("a", 10)]

    scheduler.add_request(make_request("c", prompt_length=1, output_length=1))
    batch = scheduler.schedule().batch
    assert batch is not None and [item.request_id for item in batch.items] == ["a"]
    assert [entry.request.request_id for entry in scheduler.waiting] == ["b", "c"]
    assert scheduler.complete(batch, RunnerOutput((ItemOutput("a", 11),))) == [
        TokenEvent("a", 11), FinishedEvent("a", "length"),
    ]
    assert kv.free_blocks == kv.total_blocks

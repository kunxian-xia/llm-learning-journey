"""Unit tests for Scheduler.schedule() batch selection policy."""

import pytest

from infer_runtime.paged_kv import PagedKVCacheManager
from infer_runtime.scheduler import Scheduler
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

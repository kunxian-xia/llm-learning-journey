"""Unit tests for Scheduler.schedule() batch selection policy."""

import pytest

from infer_runtime.scheduler import Scheduler
from infer_runtime.types import FinishedEvent, ScheduleResult, TokenEvent
from tests.fakes import FakeKVCacheManager, FakeRunner, drive, make_config, make_request


def make_scheduler(
    total_blocks: int = 64, block_size: int = 4, **config_overrides
) -> tuple[Scheduler, FakeKVCacheManager]:
    kv = FakeKVCacheManager(total_blocks=total_blocks, block_size=block_size)
    scheduler = Scheduler(make_config(**config_overrides), kv)
    return scheduler, kv


def batch_ids(result: ScheduleResult) -> tuple[str, ...]:
    assert result.batch is not None
    return tuple(item.request_id for item in result.batch.items)


def finished_ids(result: ScheduleResult) -> set[str]:
    return {event.request_id for event in result.events if isinstance(event, FinishedEvent)}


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


def test_only_final_chunk_samples_and_switches_to_decode() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("r1", prompt_length=6, output_length=2))
    runner = FakeRunner()

    result = scheduler.schedule()  # chunk 0:4, partial
    events = scheduler.complete(result.batch, runner.run(result.batch))
    assert events == []
    state = scheduler.running["r1"]
    assert state.prefill_cursor == 4
    assert state.phase == "prefill"

    result = scheduler.schedule()  # chunk 4:6, final
    item = result.batch.items[0]
    assert item.input_ids == (4, 5)
    assert item.context_length_before == 4
    assert item.sample_next_token is True

    events = scheduler.complete(result.batch, runner.run(result.batch))
    assert events == [TokenEvent(request_id="r1", token_id=1000)]
    state = scheduler.running["r1"]
    assert state.phase == "decode"
    assert state.pending_decode_token_id == 1000


def test_decode_item_consumes_pending_token() -> None:
    scheduler, _ = make_scheduler()
    scheduler.add_request(make_request("r1", prompt_length=6, output_length=2))
    runner = FakeRunner()

    for _ in range(2):  # two prefill chunks
        result = scheduler.schedule()
        scheduler.complete(result.batch, runner.run(result.batch))

    result = scheduler.schedule()
    item = result.batch.items[0]
    assert item.phase == "decode"
    assert item.input_ids == (1000,)
    assert item.context_length_before == 6  # prompt fully committed, pending token not yet

    events = scheduler.complete(result.batch, runner.run(result.batch))
    assert [(event.request_id, event.token_id) for event in events if isinstance(event, TokenEvent)] == [
        ("r1", 1001)
    ]
    assert isinstance(events[-1], FinishedEvent)
    assert events[-1].reason == "length"
    assert scheduler.running == {}


def test_mixed_batch_of_decode_and_prefill() -> None:
    scheduler, _ = make_scheduler(max_batch_tokens=8)
    scheduler.add_request(make_request("fast", prompt_length=2, output_length=4))
    scheduler.add_request(make_request("slow", prompt_length=8, output_length=1))
    runner = FakeRunner()

    result = scheduler.schedule()  # both prompts fit one batch; only "fast" samples (final chunk)
    scheduler.complete(result.batch, runner.run(result.batch))

    result = scheduler.schedule()
    assert batch_ids(result) == ("fast", "slow")
    phases = {item.request_id: item.phase for item in result.batch.items}
    assert phases == {"fast": "decode", "slow": "prefill"}


def test_max_batch_seqs_respected() -> None:
    scheduler, _ = make_scheduler(max_batch_seqs=2)
    for name in ("a", "b", "c"):
        scheduler.add_request(make_request(name, prompt_length=2, output_length=1))

    result = scheduler.schedule()

    assert len(result.batch.items) == 2


def test_spare_capacity_goes_to_smaller_later_work() -> None:
    scheduler, kv = make_scheduler(max_batch_tokens=4)
    scheduler.add_request(make_request("r", prompt_length=2, output_length=4))  # chunk cost 2, decode cost 1
    scheduler.add_request(make_request("big", prompt_length=4, output_length=1))  # chunk cost 4
    scheduler.add_request(make_request("small", prompt_length=2, output_length=1))  # chunk cost 2
    runner = FakeRunner()

    result = scheduler.schedule()
    # r's chunk (2) leaves 2 spare tokens: "big" (4) does not fit, "small" (2) does.
    assert batch_ids(result) == ("r", "small")
    scheduler.complete(result.batch, runner.run(result.batch))

    result = scheduler.schedule()
    assert batch_ids(result) == ("r",)  # the decode (1) leaves 3 spare: "big" (4) still does not fit
    scheduler.complete(result.batch, runner.run(result.batch))

    events = drive(scheduler, runner)
    assert not any(isinstance(event, FinishedEvent) and event.reason != "length" for event in events)
    assert scheduler.running == {}
    assert kv.free_blocks == kv.total_blocks


def test_blocked_waiting_requests_accrue_admission_bypasses() -> None:
    scheduler, _ = make_scheduler(max_running_requests=1)
    scheduler.add_request(make_request("a", prompt_length=4, output_length=4))
    scheduler.add_request(make_request("b", prompt_length=4, output_length=1))
    runner = FakeRunner()

    result = scheduler.schedule()
    assert batch_ids(result) == ("a",)  # room for one: "b" stays waiting
    scheduler.complete(result.batch, runner.run(result.batch))
    assert scheduler.waiting[0].admission_bypasses == 1

    result = scheduler.schedule()
    scheduler.complete(result.batch, runner.run(result.batch))
    assert scheduler.waiting[0].admission_bypasses == 2

    scheduler.cancel("a")  # room opens
    result = scheduler.schedule()
    assert batch_ids(result) == ("b",)
    scheduler.complete(result.batch, runner.run(result.batch))
    assert scheduler.running == {} and scheduler.waiting == []


def test_budget_skipped_candidate_is_admitted_and_eventually_served() -> None:
    scheduler, _ = make_scheduler(
        max_batch_tokens=6, max_batch_seqs=4, max_admission_bypasses=8, max_batch_bypasses=8
    )
    scheduler.add_request(make_request("first", prompt_length=8, output_length=1))  # chunks 4+4
    scheduler.add_request(make_request("second", prompt_length=4, output_length=1))  # chunk 4
    runner = FakeRunner()

    result = scheduler.schedule()
    assert batch_ids(result) == ("first",)  # 4+4 > 6, so "second" is skipped and accrues one bypass
    scheduler.complete(result.batch, runner.run(result.batch))
    # "second" was still selected as a candidate, so it entered the running pool and accrues batch bypasses.
    assert scheduler.waiting == []
    assert scheduler._fairness["second"].batch_bypasses == 1

    result = scheduler.schedule()
    assert batch_ids(result) == ("first",)
    scheduler.complete(result.batch, runner.run(result.batch))  # "first" finishes
    assert scheduler._fairness["second"].batch_bypasses == 2

    result = scheduler.schedule()
    assert batch_ids(result) == ("second",)
    scheduler.complete(result.batch, runner.run(result.batch))

    assert scheduler.running == {} and scheduler.waiting == []


def test_batch_bypass_boost_prioritizes_starved_running_request() -> None:
    scheduler, _ = make_scheduler(
        max_batch_tokens=64, max_batch_seqs=1, max_admission_bypasses=8, max_batch_bypasses=2
    )
    scheduler.add_request(make_request("long-prompt", prompt_length=8, output_length=2))
    scheduler.add_request(make_request("short-prompt", prompt_length=4, output_length=1))
    runner = FakeRunner()

    for _ in range(2):  # one item per batch: the decode-sized short prompt starves behind the long one
        result = scheduler.schedule()
        assert batch_ids(result) == ("long-prompt",)
        scheduler.complete(result.batch, runner.run(result.batch))

    result = scheduler.schedule()
    # short-prompt reached max_batch_bypasses and must lead over long-prompt's cheap decode.
    assert batch_ids(result) == ("short-prompt",)
    scheduler.complete(result.batch, runner.run(result.batch))

    result = scheduler.schedule()
    assert batch_ids(result) == ("long-prompt",)
    scheduler.complete(result.batch, runner.run(result.batch))
    assert scheduler.running == {}


def test_capacity_pressure_defers_instead_of_terminating() -> None:
    scheduler, kv = make_scheduler(total_blocks=7)
    scheduler.add_request(make_request("a", prompt_length=16, output_length=1))
    scheduler.add_request(make_request("b", prompt_length=16, output_length=1))
    kv.cow_blocks = {"a": 3, "b": 3}  # each request's first chunk then needs 4 blocks; the pool holds 7
    runner = FakeRunner()

    result = scheduler.schedule()
    assert batch_ids(result) == ("a",)  # combined need 8 > free 7: shrink keeps the leading item
    scheduler.complete(result.batch, runner.run(result.batch))
    assert "b" in scheduler.running  # deferred, not terminated
    assert kv.free_blocks == 3

    result = scheduler.schedule()
    # b's chunk needs 4 > free 3 but 4 <= total 7: temporary pressure, not unrunnable.
    assert batch_ids(result) == ("a",)
    scheduler.complete(result.batch, runner.run(result.batch))
    assert finished_ids(result) == set()
    assert "b" in scheduler.running

    scheduler.cancel("a")  # return capacity
    result = scheduler.schedule()
    assert batch_ids(result) == ("b",)
    scheduler.complete(result.batch, runner.run(result.batch))

    drive(scheduler, runner)
    assert kv.free_blocks == kv.total_blocks


def test_single_item_prepare_failure_defers_when_requirement_fits_pool() -> None:
    scheduler, kv = make_scheduler(total_blocks=7)
    scheduler.add_request(make_request("holder", prompt_length=16, output_length=1))
    scheduler.add_request(make_request("solo", prompt_length=4, output_length=1))
    kv.cow_blocks = {"holder": 3, "solo": 3}  # each first chunk needs 4 blocks
    runner = FakeRunner()

    result = scheduler.schedule()
    assert batch_ids(result) == ("holder",)  # combined 8 > free 7: shrink to the leading item
    scheduler.complete(result.batch, runner.run(result.batch))
    assert kv.free_blocks == 3

    result = scheduler.schedule()
    assert batch_ids(result) == ("holder",)  # solo's 4-block chunk does not fit free 3...
    scheduler.complete(result.batch, runner.run(result.batch))
    assert finished_ids(result) == set()  # ...but 4 fits the 7-block pool, so it is deferred only

    events = drive(scheduler, runner)
    assert not any(
        isinstance(event, FinishedEvent) and event.reason == "unrunnable" for event in events
    )
    assert kv.free_blocks == kv.total_blocks


def test_unrunnable_when_estimate_exceeds_pool() -> None:
    scheduler, kv = make_scheduler(total_blocks=7)
    scheduler.add_request(make_request("u", prompt_length=4, output_length=1))
    kv.cow_blocks = {"u": 99}  # the next operation's need now exceeds the whole pool

    result = scheduler.schedule()

    assert result.batch is None
    assert finished_ids(result) == {"u"}
    event = next(item for item in result.events if isinstance(item, FinishedEvent))
    assert event.reason == "unrunnable"
    assert scheduler.running == {}
    assert kv.free_blocks == kv.total_blocks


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

"""Runs the static contract scenario from test_e2e.py against the real scheduler."""

from infer_runtime.scheduler import Scheduler
from infer_runtime.types import FinishedEvent, TokenEvent
from tests.e2e.test_e2e import make_requests, run_contract_scenario
from tests.fakes import FakeKVCacheManager, FakeRunner, drive, make_config
from tests.fakes import make_request as runtime_request


def make_contract_scheduler() -> tuple[Scheduler, FakeKVCacheManager]:
    kv = FakeKVCacheManager(total_blocks=16, block_size=4)
    scheduler = Scheduler(
        make_config(
            max_batch_tokens=16,
            max_batch_seqs=3,
            max_prefill_chunk_tokens=4,
            max_context_length=64,
        ),
        kv,
    )
    return scheduler, kv


def test_contract_scenario_accepts_the_real_scheduler() -> None:
    scheduler, _ = make_contract_scheduler()
    run_contract_scenario(scheduler, FakeRunner())


def test_contract_requests_generate_expected_token_streams() -> None:
    scheduler, kv = make_contract_scheduler()
    runner = FakeRunner()
    for request in make_requests():
        scheduler.add_request(request)

    events = drive(scheduler, runner)

    tokens: dict[str, list[int]] = {}
    finishes: dict[str, str] = {}
    for event in events:
        if isinstance(event, TokenEvent):
            tokens.setdefault(event.request_id, []).append(event.token_id)
        elif isinstance(event, FinishedEvent):
            finishes[event.request_id] = event.reason

    assert tokens == {
        "long": [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007],
        "medium": [1000, 1001],
        "short": [1000, 1001],
    }
    assert finishes == {"long": "length", "medium": "length", "short": "length"}
    assert scheduler.running == {}
    assert kv.free_blocks == kv.total_blocks


def test_runtime_requests_flow_through_the_contract_scenario_types() -> None:
    """The scenario's placeholder request dataclass is duck-type compatible."""
    scheduler, kv = make_contract_scheduler()
    for request in (
        runtime_request("a", prompt_length=4, output_length=2),
        runtime_request("b", prompt_length=2, output_length=1),
    ):
        scheduler.add_request(request)

    events = drive(scheduler, FakeRunner())

    assert {event.request_id for event in events if isinstance(event, FinishedEvent)} == {"a", "b"}
    assert kv.free_blocks == kv.total_blocks

"""Drives the real scheduler through the three-request contract scenario.

The scenario encodes the synchronous internal scheduler methods from
``system_api.md``: three concurrent requests must drain to completion with
per-request token streams, and every handle must be released.
"""

from infer_runtime.paged_kv import PagedKVCacheManager
from infer_runtime.scheduler import Scheduler
from infer_runtime.types import FinishedEvent, ReadyBatch, TokenEvent, TokenizedRequest
from tests.conftest import FakeRunner, drive, make_config, make_kv
from tests.conftest import make_request as runtime_request


def make_requests() -> tuple[TokenizedRequest, ...]:
    return (
        runtime_request("long", prompt_length=12, output_length=8),
        runtime_request("medium", prompt_length=6, output_length=2),
        runtime_request("short", prompt_length=2, output_length=2),
    )


def run_contract_scenario(scheduler: Scheduler, runner: FakeRunner) -> None:
    """Drive add/schedule/complete (or fail) until no work remains."""
    for request in make_requests():
        scheduler.add_request(request)

    observed: list[object] = []
    while True:
        result = scheduler.schedule()
        observed.extend(result.events)
        if result.batch is None:
            break

        batch: ReadyBatch = result.batch
        try:
            output = runner.run(batch)
        except Exception as error:
            observed.extend(scheduler.fail(batch, error))
        else:
            observed.extend(scheduler.complete(batch, output))

    assert observed


def make_contract_scheduler() -> tuple[Scheduler, PagedKVCacheManager]:
    kv = make_kv(total_blocks=16, block_size=4)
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

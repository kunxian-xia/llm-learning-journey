"""Drives the real scheduler, real Qwen2.5 runner, and real paged KV cache manager.

The scenario encodes the synchronous internal scheduler methods from
``system_api.md``: three concurrent requests must drain to completion with one
``TokenEvent`` per generated token, and every KV block must return to the pool.
The model is a tiny randomly initialized Qwen2ForCausalLM, so the sampled token
ids are arbitrary; assertions are structural, not value-based.
"""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from infer_runtime.runner import make_qwen25_runner
from infer_runtime.scheduler import Scheduler
from infer_runtime.types import (
    FinishedEvent,
    ReadyBatch,
    SamplingConfig,
    TokenEvent,
    TokenizedRequest,
)
from tests.conftest import make_config
from tests.conftest import make_request as runtime_request

GREEDY = SamplingConfig(temperature=0.0)
NUM_BLOCKS = 16
BLOCK_SIZE = 4


def tiny_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        attention_dropout=0.0,
    )


def make_requests() -> tuple[TokenizedRequest, ...]:
    return (
        runtime_request("long", prompt_length=4, output_length=4, sampling=GREEDY),
        runtime_request("medium", prompt_length=3, output_length=2, sampling=GREEDY),
        runtime_request("short", prompt_length=2, output_length=2, sampling=GREEDY),
    )


def make_stack() -> tuple[Scheduler, object, object]:
    """Scheduler wired to the runner's own KV cache manager over a tiny model."""
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(tiny_config()).eval()
    runner = make_qwen25_runner(model, num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    scheduler = Scheduler(
        make_config(
            max_batch_tokens=NUM_BLOCKS,
            max_batch_seqs=3,
            max_prefill_chunk_tokens=BLOCK_SIZE,
            max_context_length=tiny_config().max_position_embeddings,
        ),
        runner.manager,
    )
    return scheduler, runner, runner.manager


def run_contract_scenario(scheduler: Scheduler, runner) -> None:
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


def test_contract_scenario_accepts_the_real_scheduler() -> None:
    scheduler, runner, _ = make_stack()
    run_contract_scenario(scheduler, runner)


def test_contract_requests_generate_expected_token_streams() -> None:
    scheduler, runner, kv = make_stack()
    for request in make_requests():
        scheduler.add_request(request)

    events: list[object] = []
    result = scheduler.schedule()
    while result.batch is not None:
        events.extend(result.events)
        events.extend(scheduler.complete(result.batch, runner.run(result.batch)))
        result = scheduler.schedule()
    events.extend(result.events)

    tokens: dict[str, list[int]] = {}
    finishes: dict[str, str] = {}
    for event in events:
        if isinstance(event, TokenEvent):
            tokens.setdefault(event.request_id, []).append(event.token_id)
        elif isinstance(event, FinishedEvent):
            finishes[event.request_id] = event.reason

    assert sorted(tokens) == ["long", "medium", "short"]
    assert len(tokens["long"]) == 4
    assert len(tokens["medium"]) == 2
    assert len(tokens["short"]) == 2
    assert finishes == {"long": "length", "medium": "length", "short": "length"}
    assert scheduler.running == {}
    assert kv.free_blocks == kv.total_blocks

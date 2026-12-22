"""Scheduler e2e against the real Qwen2.5-0.5B-Instruct checkpoint on GPU.

The scenario encodes the synchronous internal scheduler methods from
``system_api.md``: three concurrent requests must drain to completion with one
``TokenEvent`` per generated token, and every KV block must return to the pool.
The model runs greedily (temperature 0), so runs are deterministic; assertions
are structural — token counts, finish reasons, and block release — not
value-based.
"""

import pytest
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen2ForCausalLM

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

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the scheduler e2e runs the real model on GPU"
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

GREEDY = SamplingConfig(temperature=0.0)
NUM_BLOCKS = 16
BLOCK_SIZE = 8
OUTPUT_TOKENS = {"long": 4, "medium": 2, "short": 2}
PROMPTS = {
    "long": "Write a three-line poem about rain.",
    "medium": "List three colors, separated by commas.",
    "short": "What is 17 + 25?",
}


def make_requests(tokenizer) -> tuple[TokenizedRequest, ...]:
    return tuple(
        TokenizedRequest(
            request_id=request_id,
            prompt_token_ids=tuple(tokenizer(text, add_special_tokens=False).input_ids),
            max_new_tokens=OUTPUT_TOKENS[request_id],
            stop_token_ids=frozenset(),
            sampling=GREEDY,
        )
        for request_id, text in PROMPTS.items()
    )


def make_stack() -> tuple[Scheduler, object, object, AutoTokenizer]:
    """Scheduler wired to the runner's own KV cache manager over the real model."""
    checkpoint = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = Qwen2ForCausalLM.from_pretrained(checkpoint, dtype=torch.float16).eval().to("cuda")
    runner = make_qwen25_runner(model, num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)
    scheduler = Scheduler(
        make_config(
            max_batch_tokens=32,
            max_batch_seqs=3,
            max_prefill_chunk_tokens=8,
            max_context_length=256,
        ),
        runner.manager,
    )
    return scheduler, runner, runner.manager, tokenizer


def run_contract_scenario(scheduler: Scheduler, runner, requests) -> None:
    """Drive add/schedule/complete (or fail) until no work remains."""
    for request in requests:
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
    scheduler, runner, _, tokenizer = make_stack()
    run_contract_scenario(scheduler, runner, make_requests(tokenizer))


def test_contract_requests_generate_expected_token_streams() -> None:
    scheduler, runner, kv, tokenizer = make_stack()
    requests = make_requests(tokenizer)
    for request in requests:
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
    assert {key: len(ids) for key, ids in tokens.items()} == OUTPUT_TOKENS
    assert finishes == {"long": "length", "medium": "length", "short": "length"}
    assert scheduler.running == {}
    assert kv.free_blocks == kv.total_blocks

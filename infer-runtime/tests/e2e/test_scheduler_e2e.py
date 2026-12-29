"""Scheduler e2e coverage with the real Qwen2.5-0.5B-Instruct checkpoint on GPU."""

import asyncio
import logging

import pytest
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen2ForCausalLM

from infer_runtime import AsyncScheduler
from infer_runtime.runner import ModelRunner, make_qwen25_runner
from infer_runtime.scheduler import Scheduler
from infer_runtime.types import (
    FinishedEvent,
    ReadyBatch,
    SamplingConfig,
    TokenEvent,
    TokenizedRequest,
)
from tests.conftest import make_config

logger = logging.getLogger(__name__)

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
ASYNC_PROMPTS = {
    "support": "Write a two-sentence apology to a customer whose delivery arrived one day late.",
    "incident": "Summarize this incident for the on-call handoff in two bullet points. "
    "At 09:10 UTC checkout errors rose after a pricing service deploy. Rolling back at 09:25 restored checkout. "
    "No payments were lost. The next shift should review the deployment health check and alert thresholds.",
    "handoff": "Write a short handoff for the next receptionist. The 2 p.m. dentist appointment moved to Thursday. "
    "Call the patient after 10 a.m. to confirm, and ask whether they need an interpreter.",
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


@pytest.fixture(scope="module")
def checkpoint_model() -> tuple[Qwen2ForCausalLM, PreTrainedTokenizerBase]:
    checkpoint = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = Qwen2ForCausalLM.from_pretrained(checkpoint, dtype=torch.float16).eval().to("cuda")
    return model, tokenizer


def make_stack(model: Qwen2ForCausalLM, num_blocks: int = NUM_BLOCKS) -> tuple[Scheduler, ModelRunner]:
    """Scheduler wired to the runner's own KV cache manager over the real model."""
    runner = make_qwen25_runner(model, num_blocks=num_blocks, block_size=BLOCK_SIZE)
    scheduler = Scheduler(
        make_config(
            max_batch_tokens=32,
            max_batch_seqs=3,
            max_prefill_chunk_tokens=8,
            max_context_length=256,
        ),
        runner.manager,
    )
    return scheduler, runner


def run_scheduler_until_idle(scheduler: Scheduler, runner, requests) -> None:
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


def test_sync_scheduler_processes_concurrent_requests(checkpoint_model) -> None:
    model, tokenizer = checkpoint_model
    scheduler, runner = make_stack(model)
    run_scheduler_until_idle(scheduler, runner, make_requests(tokenizer))


def test_async_scheduler_continuously_batches_text_prompts(checkpoint_model, monkeypatch: pytest.MonkeyPatch) -> None:
    model, tokenizer = checkpoint_model
    max_new_tokens = 128
    eos_token_ids = model.generation_config.eos_token_id
    stop_ids = frozenset((eos_token_ids,) if isinstance(eos_token_ids, int) else eos_token_ids)
    requests = {}
    for request_id, text in ASYNC_PROMPTS.items():
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
        )
        token_ids = tuple(tokenizer(formatted, add_special_tokens=False).input_ids)
        requests[request_id] = TokenizedRequest(request_id, token_ids, max_new_tokens, stop_ids, GREEDY)

    num_blocks = sum(
        (len(request.prompt_token_ids) + request.max_new_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        for request in requests.values()
    )
    core, runner = make_stack(model, num_blocks=num_blocks)
    scheduler = AsyncScheduler(core, runner)

    batches = []
    run = runner.run

    def record_batch(batch: ReadyBatch):
        batches.append(batch.items)
        return run(batch)

    monkeypatch.setattr(runner, "run", record_batch)

    async def collect_responses():
        # Submit the other prompts after the first request starts streaming.
        support = await scheduler.submit(requests["support"])
        worker = asyncio.create_task(scheduler.run())
        try:
            first = await anext(support)
            assert isinstance(first, TokenEvent)
            incident = await scheduler.submit(requests["incident"])
            handoff = await scheduler.submit(requests["handoff"])

            async def collect(stream):
                return [event async for event in stream]

            support_tail, incident_events, handoff_events = await asyncio.gather(
                collect(support), collect(incident), collect(handoff),
            )
            return [first, *support_tail], incident_events, handoff_events
        finally:
            await scheduler.aclose()
            await worker

    streams = asyncio.run(asyncio.wait_for(collect_responses(), timeout=60))
    assert {item.request_id for item in batches[0]} == {"support"}
    assert any(
        any(item.request_id == "support" and item.phase == "decode" for item in batch)
        and any(item.request_id != "support" and item.phase == "prefill" for item in batch)
        for batch in batches
    )
    for request, events in zip(requests.values(), streams, strict=True):
        assert all(event.request_id == request.request_id for event in events)
        finish = events[-1]
        assert isinstance(finish, FinishedEvent) and finish.reason in {"length", "stop_token"}
        assert all(isinstance(event, TokenEvent) for event in events[:-1])
        generated = [event.token_id for event in events if isinstance(event, TokenEvent)]
        if finish.reason == "length":
            assert len(generated) == max_new_tokens
        response = tokenizer.decode(generated, skip_special_tokens=True)
        logger.info("Response for %s (%s, %d tokens):\n%s", request.request_id, finish.reason, len(generated), response)
        assert response.strip()
        inputs = [item for batch in batches for item in batch if item.request_id == request.request_id]
        assert tuple(token for item in inputs if item.phase == "prefill" for token in item.input_ids) == (
            request.prompt_token_ids
        )
        assert [item.input_ids[0] for item in inputs if item.phase == "decode"] == (
            generated[:-1] if finish.reason == "length" else generated
        )

    assert core.running == {}
    assert runner.manager.free_blocks == runner.manager.total_blocks

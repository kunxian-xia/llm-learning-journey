"""Shared scheduler-test machinery: request factories and runner doubles.

The KV cache manager under test is the real :class:`~infer_runtime.paged_kv.PagedKVCacheManager`
over a tiny CPU pool. The runner stays a deterministic double because unit tests
have no model weights to run: ``FakeRunner`` samples sequential token ids so
finish reasons and token streams are predictable.
"""

import torch

from infer_runtime.paged_kv import (
    KVPoolGeometry,
    PagedKVCacheManager,
    allocate_kv_pool,
)
from infer_runtime.types import (
    ItemOutput,
    ReadyBatch,
    RunnerOutput,
    SamplingConfig,
    SchedulerConfig,
    TokenizedRequest,
)


def make_kv(total_blocks: int = 64, block_size: int = 4) -> PagedKVCacheManager:
    """A real manager over a minimal CPU pool; block arithmetic is all the tests need."""
    geometry = KVPoolGeometry(
        num_layers=2,
        num_blocks=total_blocks,
        block_size=block_size,
        num_kv_heads=1,
        head_dim=1,
    )
    pool = allocate_kv_pool(geometry, torch.device("cpu"), torch.float32)
    return PagedKVCacheManager(pool)


def make_request(
    request_id: str,
    prompt_length: int,
    output_length: int,
    stop_token_ids: frozenset[int] = frozenset(),
) -> TokenizedRequest:
    return TokenizedRequest(
        request_id=request_id,
        prompt_token_ids=tuple(range(prompt_length)),
        max_new_tokens=output_length,
        stop_token_ids=stop_token_ids,
        sampling=SamplingConfig(),
    )


def make_config(**overrides: int | None) -> SchedulerConfig:
    values: dict[str, int | None] = {
        "max_batch_tokens": 64,
        "max_batch_seqs": 4,
        "max_prefill_chunk_tokens": 4,
        "max_context_length": 64,
    }
    values.update(overrides)
    return SchedulerConfig(**values)  # type: ignore[arg-type]


class FakeRunner:
    """Samples sequential token ids: a request's n-th sampled token is ``base + n - 1``."""

    def __init__(self, base_token: int = 1000) -> None:
        self.base_token = base_token
        self._sampled: dict[str, int] = {}

    def run(self, batch: ReadyBatch) -> RunnerOutput:
        outputs: list[ItemOutput] = []
        for item in batch.items:
            sampled: int | None = None
            if item.sample_next_token:
                count = self._sampled.get(item.request_id, 0) + 1
                self._sampled[item.request_id] = count
                sampled = self.base_token + count - 1
            outputs.append(ItemOutput(request_id=item.request_id, sampled_token_id=sampled))
        return RunnerOutput(items=tuple(outputs))


class FailingRunner:
    """Runner whose ``run`` always raises, for exercising the failure path."""

    def __init__(self, message: str = "runner exploded") -> None:
        self.message = message

    def run(self, batch: ReadyBatch) -> RunnerOutput:
        raise RuntimeError(self.message)


def drive(scheduler, runner, max_iterations: int = 200) -> list[object]:
    """Run schedule/run/complete rounds until every request has finished."""
    events: list[object] = []
    for _ in range(max_iterations):
        result = scheduler.schedule()
        events.extend(result.events)
        if result.batch is not None:
            events.extend(scheduler.complete(result.batch, runner.run(result.batch)))
            continue
        if not scheduler.running and not scheduler.waiting:
            return events
    raise AssertionError("scheduler did not drain within the iteration bound")

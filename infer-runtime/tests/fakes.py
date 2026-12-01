"""Deterministic test doubles for the KV cache manager and the model runner."""

import math
from dataclasses import dataclass, field

from infer_runtime.types import (
    BatchItem,
    CachedPrefix,
    CacheHandle,
    ItemOutput,
    KVBatchLayout,
    ReadyBatch,
    RunnerOutput,
    SamplingConfig,
    SchedulerConfig,
    TokenizedRequest,
)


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


@dataclass
class FakeLayout(KVBatchLayout):
    """Layout recording the physical grant per handle and per handle token count."""

    blocks_by_handle: dict[CacheHandle, int] = field(default_factory=dict)
    tokens_by_handle: dict[CacheHandle, int] = field(default_factory=dict)
    settled: bool = False  # True once committed or aborted


@dataclass
class _HandleState:
    blocks: int = 0
    tokens: int = 0


class FakeKVCacheManager:
    """A counted block pool whose estimates exactly match its allocations.

    ``prepare_batch`` packs each item's tokens into ``block_size`` blocks and
    charges ``cow_blocks[request_id]`` extra blocks per item, emulating
    copy-on-write of shared history. A batch is refused (``None``) when the
    summed need exceeds current free blocks; estimates return the same need,
    so the scheduler's advisory checks see exactly what ``prepare_batch``
    would allocate.
    """

    def __init__(self, total_blocks: int, block_size: int = 4) -> None:
        self._total_blocks = total_blocks
        self._block_size = block_size
        self._free_blocks = total_blocks
        self._handles: dict[CacheHandle, _HandleState] = {}
        self.cow_blocks: dict[str, int] = {}
        self.released: set[CacheHandle] = set()

    @property
    def total_blocks(self) -> int:
        return self._total_blocks

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def free_blocks(self) -> int:
        return self._free_blocks

    def open(self, token_ids: tuple[int, ...]) -> CachedPrefix:
        handle = CacheHandle()
        self._handles[handle] = _HandleState()
        return CachedPrefix(handle=handle, matched_tokens=0)

    def _item_need(self, item: BatchItem) -> int:
        handle = item.cache_handle
        state = self._require_live(handle)
        tokens_after = state.tokens + len(item.input_ids)
        blocks_after = math.ceil(tokens_after / self._block_size) + self.cow_blocks.get(item.request_id, 0)
        return blocks_after - state.blocks

    def estimate_additional_blocks(self, handle: CacheHandle, item: BatchItem) -> int:
        return self._item_need(item)

    def prepare_batch(self, items: tuple[BatchItem, ...]) -> KVBatchLayout | None:
        need_by_handle: dict[CacheHandle, int] = {}
        tokens_by_handle: dict[CacheHandle, int] = {}
        for item in items:
            handle = item.cache_handle
            self._require_live(handle)
            need_by_handle[handle] = need_by_handle.get(handle, 0) + self._item_need(item)
            tokens_by_handle[handle] = tokens_by_handle.get(handle, 0) + len(item.input_ids)
        needed = sum(need_by_handle.values())
        if needed > self._free_blocks:
            return None
        self._free_blocks -= needed
        for handle, blocks in need_by_handle.items():
            state = self._handles[handle]
            state.blocks += blocks
            state.tokens += tokens_by_handle[handle]
        return FakeLayout(blocks_by_handle=need_by_handle, tokens_by_handle=tokens_by_handle)

    def commit_batch(self, layout: KVBatchLayout) -> None:
        assert isinstance(layout, FakeLayout) and not layout.settled, "commit of unsettled layout"
        layout.settled = True

    def abort_batch(self, layout: KVBatchLayout) -> None:
        assert isinstance(layout, FakeLayout) and not layout.settled, "abort of unsettled layout"
        layout.settled = True
        for handle, blocks in layout.blocks_by_handle.items():
            state = self._handles[handle]
            state.blocks -= blocks
            state.tokens -= layout.tokens_by_handle[handle]
        self._free_blocks += sum(layout.blocks_by_handle.values())

    def release(self, handle: CacheHandle) -> None:
        state = self._require_live(handle)
        self._free_blocks += state.blocks
        del self._handles[handle]
        self.released.add(handle)

    def _require_live(self, handle: CacheHandle) -> _HandleState:
        state = self._handles.get(handle)
        assert state is not None, "handle used after release"
        return state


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

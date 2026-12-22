"""Shared scheduler-test machinery: request and pool factories.

The KV cache manager under test is the real :class:`~infer_runtime.paged_kv.PagedKVCacheManager`
over a tiny CPU pool (unit tests), or the runner-owned one over a tiny real Qwen2.5
model (e2e contract test).
"""

import torch

from infer_runtime.paged_kv import (
    KVPoolGeometry,
    PagedKVCacheManager,
    allocate_kv_pool,
)
from infer_runtime.types import SamplingConfig, SchedulerConfig, TokenizedRequest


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
    sampling: SamplingConfig | None = None,
) -> TokenizedRequest:
    return TokenizedRequest(
        request_id=request_id,
        prompt_token_ids=tuple(range(prompt_length)),
        max_new_tokens=output_length,
        stop_token_ids=stop_token_ids,
        sampling=sampling or SamplingConfig(),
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

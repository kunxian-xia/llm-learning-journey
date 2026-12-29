"""Shared data types for the inference serving system.

These mirror the ``Shared types`` section of ``system_api.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


class CacheHandle:
    """Opaque per-request reservation owned by the KV cache manager.

    The scheduler never inspects a handle; it only carries it between manager
    calls. The manager retains it from :meth:`~infer_runtime.kv_cache.KVCacheManager.open`
    until :meth:`~infer_runtime.kv_cache.KVCacheManager.release`.
    """

    __slots__ = ()


class KVBatchLayout:
    """Opaque runner-facing description of a prepared batch.

    Describes block tables, physical write slots, and lengths or positions for
    one :class:`~infer_runtime.types.ReadyBatch`. The manager owns the physical
    representation.
    """

    __slots__ = ()


@dataclass(frozen=True)
class CachedPrefix:
    """A cache handle minted by `open`, plus the resident prefix it already covers."""

    handle: CacheHandle
    matched_tokens: int


RequestId = str
Phase = Literal["prefill", "decode"]
FinishReason = Literal["stop_token", "length", "cancelled", "unrunnable", "error"]


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling policy applied by the runner wherever ``sample_next_token`` is set."""

    temperature: float = 1.0  # 0.0 denotes greedy decoding
    top_k: int = 0  # keep the k highest-probability tokens; 0 disables
    top_p: float = 1.0  # nucleus: smallest set with cumulative probability >= top_p; 1.0 disables
    seed: int = 0  # seeds the per-request sampling RNG for reproducibility


@dataclass(frozen=True)
class TokenizedRequest:
    request_id: RequestId
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: frozenset[int]
    sampling: SamplingConfig


@dataclass
class RunningRequest:
    """Scheduler-owned mutable state for one admitted request."""

    request: TokenizedRequest
    phase: Phase
    prefill_cursor: int
    generated_token_count: int
    pending_decode_token_id: int | None
    cache_handle: CacheHandle
    cancel_requested: bool = False
    generated_token_ids: list[int] = field(default_factory=list)  # Includes the pending sample.
    replay_input_ids: tuple[int, ...] = ()  # Committed history to rebuild after preemption.


@dataclass(frozen=True)
class SchedulerConfig:
    max_batch_tokens: int
    max_batch_seqs: int
    max_prefill_chunk_tokens: int
    max_context_length: int
    max_running_requests: int | None = None
    max_admission_bypasses: int = 8
    max_batch_bypasses: int = 8


@dataclass(frozen=True)
class BatchItem:
    request_id: RequestId
    phase: Phase
    input_ids: tuple[int, ...]
    context_length_before: int
    cache_handle: CacheHandle
    sample_next_token: bool
    # Sampling policy for this step; the runner reads it where `sample_next_token` is set.
    sampling: SamplingConfig = field(default_factory=SamplingConfig)


@dataclass(frozen=True)
class ReadyBatch:
    items: tuple[BatchItem, ...]
    kv_layout: KVBatchLayout


@dataclass(frozen=True)
class ScheduleResult:
    batch: ReadyBatch | None
    events: tuple[Event, ...]


@dataclass(frozen=True)
class ItemOutput:
    request_id: RequestId
    sampled_token_id: int | None


@dataclass(frozen=True)
class RunnerOutput:
    items: tuple[ItemOutput, ...]


@dataclass(frozen=True)
class TokenEvent:
    request_id: RequestId
    token_id: int


@dataclass(frozen=True)
class FinishedEvent:
    request_id: RequestId
    reason: FinishReason


Event = TokenEvent | FinishedEvent

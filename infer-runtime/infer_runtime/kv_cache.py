"""KV cache manager interface used by the scheduler.

This mirrors the ``KV cache manager API`` section of ``system_api.md``. The
manager owns the physical block representation; handles and batch layouts are
opaque to the scheduler.
"""

from typing import Protocol

from .types import BatchItem, CacheHandle, KVBatchLayout, TokenizedRequest


class KVCacheManager(Protocol):
    """Reservation and allocation interface the scheduler programs against."""

    @property
    def total_blocks(self) -> int:
        """Total physical KV blocks in the pool."""
        ...

    @property
    def block_size(self) -> int:
        """Number of token slots per KV block."""
        ...

    def acquire(self, request: TokenizedRequest) -> CacheHandle:
        """Mint the handle owning a newly admitted request's reservation."""
        ...

    def estimate_additional_blocks(self, handle: CacheHandle, item: BatchItem) -> int:
        """Estimate additional blocks needed to prepare ``item``'s KV writes.

        Advisory; includes block rounding and copy-on-write requirements.
        """
        ...

    def prepare_batch(self, items: tuple[BatchItem, ...]) -> KVBatchLayout | None:
        """Atomically allocate slots for all KV writes in ``items``.

        Returns ``None`` without retaining a partial allocation when current
        capacity cannot cover the batch.
        """
        ...

    def commit_batch(self, layout: KVBatchLayout) -> None:
        """Mark an executed batch's KV writes as committed history."""
        ...

    def abort_batch(self, layout: KVBatchLayout) -> None:
        """Discard an uncommitted batch's allocations after a runner failure."""
        ...

    def release(self, handle: CacheHandle) -> None:
        """Free the request's physical blocks and reservation claim."""
        ...

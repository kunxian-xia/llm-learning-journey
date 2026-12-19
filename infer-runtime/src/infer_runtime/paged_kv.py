"""Minimal paged KV cache manager: free-list allocation, no prefix caching.

This implements the ``KVCacheManager`` contract from ``system_api.md`` and owns the
GPU-resident KV pool. Blocks are handed out on demand from a free list and a batch
is prepared with every block it needs or with none. Prefix matching, copy-on-write
and eviction are left to a later manager; this one exists so a model runner has real
physical slots to write to.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import torch

from .types import BatchItem, CachedPrefix, CacheHandle, KVBatchLayout


@dataclass(frozen=True)
class KVPoolGeometry:
    """Shape of the KV pool shared by every sequence."""

    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class KVPool:
    """KV storage of shape ``[layers, blocks, block_size, kv_heads, head_dim]`` for K and V."""

    geometry: KVPoolGeometry
    k: torch.Tensor
    v: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.k.device

    @property
    def dtype(self) -> torch.dtype:
        return self.k.dtype


def kv_bytes_per_token(geometry: KVPoolGeometry, dtype: torch.dtype) -> int:
    """Bytes of K and V that one token occupies across all layers."""
    element = torch.empty((), dtype=dtype).element_size()
    return 2 * geometry.num_layers * geometry.num_kv_heads * geometry.head_dim * element


def allocate_kv_pool(geometry: KVPoolGeometry, device: torch.device, dtype: torch.dtype) -> KVPool:
    """Allocate an uninitialized KV pool. Slots become valid only once written."""
    shape = (geometry.num_layers, geometry.num_blocks, geometry.block_size,
             geometry.num_kv_heads, geometry.head_dim)
    return KVPool(geometry, torch.empty(shape, device=device, dtype=dtype),
                  torch.empty(shape, device=device, dtype=dtype))


@dataclass(frozen=True)
class PagedKVLayout(KVBatchLayout):
    """Physical grant for one batch. Row ``i`` of every per-sequence tensor matches ``items[i]``.

    ``block_tables`` lists each sequence's blocks in logical order; entries past a
    sequence's block count are padding (-1; 0 is a valid block id). ``slot_mapping`` gives the flat pool row
    (``block_id * block_size + offset``) of each token in the batch, in item order.
    """

    block_tables: torch.Tensor  # int32 [num_seqs, max_blocks]
    seq_lens: torch.Tensor  # int32 [num_seqs]; valid KV length once this batch is written
    num_new_tokens: torch.Tensor  # int32 [num_seqs]; tokens this batch writes per sequence
    slot_mapping: torch.Tensor  # int64 [total_tokens]
    # Python-side bookkeeping for commit and abort; not read by the runner.
    new_lengths: tuple[int, ...]  # tokens written per item
    added_blocks: tuple[tuple[int, ...], ...]  # blocks this layout allocated per item

    def to(self, device: torch.device | str) -> PagedKVLayout:
        """Move every layout tensor to ``device``, Python bookkeeping untouched.

        ``prepare_batch`` builds the layout on CPU and calls this method to
        place its tensors on the pool's device before registering the grant.
        Return this layout if its tensors are already on the target device,
        or a new layout with the moved tensors.
        """
        target = torch.device(device)
        if all(
            getattr(self, field.name).device == target
            for field in fields(self)
            if isinstance(getattr(self, field.name), torch.Tensor)
        ):
            return self
        return replace(
            self,
            block_tables=self.block_tables.to(target),
            seq_lens=self.seq_lens.to(target),
            num_new_tokens=self.num_new_tokens.to(target),
            slot_mapping=self.slot_mapping.to(target),
        )


def map_positions_to_slots(
    block_table: torch.Tensor, positions: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Map logical token positions to flat pool slots through a block table.

    ``block_table`` holds a sequence's physical block ids in logical order;
    ``positions`` are logical positions within the sequence. The flat slot of
    position ``p`` is ``block_table[p // block_size] * block_size + p % block_size``
    — i.e. the physical block that owns that logical position, plus the
    in-block offset. Returns int64 slots with the shape of ``positions``.

    This is the single definition of the logical-to-physical mapping; the
    manager uses it to build ``slot_mapping`` and the reference backend uses it
    to gather history. A fused paged-attention kernel performs the same
    mapping internally, tile by tile.
    """
    table = block_table.to(torch.int64)
    return table[positions // block_size] * block_size + positions % block_size


@dataclass
class _HandleState:
    blocks: list[int]  # block ids in logical order
    committed_length: int = 0


class PagedKVCacheManager:
    """Block allocator over one :class:`KVPool`.

    One batch may be in flight at a time: ``prepare_batch`` grants it, and
    ``commit_batch`` or ``abort_batch`` settles it. ``commit_batch`` advances each
    sequence's committed length; ``abort_batch`` frees the blocks that batch added
    and leaves every committed length unchanged, so a failed forward pass is never
    visible as history.
    """

    def __init__(self, pool: KVPool):
        self.pool = pool
        self._free: list[int] = list(range(pool.geometry.num_blocks))
        self._handles: dict[CacheHandle, _HandleState] = {}
        self._in_flight: tuple[PagedKVLayout, tuple[CacheHandle, ...]] | None = None

    @property
    def total_blocks(self) -> int:
        return self.pool.geometry.num_blocks

    @property
    def block_size(self) -> int:
        return self.pool.geometry.block_size

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def open(self, token_ids: tuple[int, ...]) -> CachedPrefix:
        handle = CacheHandle()
        self._handles[handle] = _HandleState(blocks=[])
        return CachedPrefix(handle=handle, matched_tokens=0)

    def estimate_additional_blocks(self, handle: CacheHandle, item: BatchItem) -> int:
        state = self._live(handle)
        return self._needed_blocks(state, len(item.input_ids))

    def prepare_batch(self, items: tuple[BatchItem, ...]) -> PagedKVLayout | None:
        if self._in_flight is not None:
            raise RuntimeError("a prepared batch is still in flight")
        if not items:
            raise ValueError("cannot prepare an empty batch")

        needs: list[int] = []
        states: list[_HandleState] = []
        seen: set[CacheHandle] = set()
        for item in items:
            state = self._live(item.cache_handle)
            if item.cache_handle in seen:
                raise ValueError(f"request {item.request_id!r} appears twice in one batch")
            seen.add(item.cache_handle)
            if item.context_length_before != state.committed_length:
                raise ValueError(
                    f"request {item.request_id!r} is at {state.committed_length} committed tokens, "
                    f"but the item starts at {item.context_length_before}"
                )
            if not item.input_ids:
                raise ValueError(f"request {item.request_id!r} has an empty input")
            states.append(state)
            needs.append(self._needed_blocks(state, len(item.input_ids)))
        if sum(needs) > len(self._free):
            return None  # not enough free blocks; nothing was allocated

        block_size = self.block_size
        tables: list[list[int]] = []
        added: list[tuple[int, ...]] = []
        slots: list[int] = []
        for item, state, need in zip(items, states, needs):
            granted = tuple(self._free.pop() for _ in range(need))
            state.blocks.extend(granted)
            added.append(granted)
            tables.append(state.blocks)
            start = state.committed_length
            positions = torch.arange(start, start + len(item.input_ids), dtype=torch.int64)
            mapped = map_positions_to_slots(
                torch.tensor(state.blocks, dtype=torch.int64), positions, block_size
            )
            slots.extend(mapped.tolist())

        width = max(len(table) for table in tables)
        block_tables = torch.full((len(items), width), -1, dtype=torch.int32)
        for row, table in enumerate(tables):
            block_tables[row, : len(table)] = torch.tensor(table, dtype=torch.int32)
        seq_lens = torch.tensor(
            [item.context_length_before + len(item.input_ids) for item in items],
            dtype=torch.int32,
        )
        layout = PagedKVLayout(
            block_tables=block_tables,
            seq_lens=seq_lens,
            num_new_tokens=torch.tensor([len(item.input_ids) for item in items],
                                        dtype=torch.int32),
            slot_mapping=torch.tensor(slots, dtype=torch.int64),
            new_lengths=tuple(len(item.input_ids) for item in items),
            added_blocks=tuple(added),
        ).to(self.pool.device)
        self._in_flight = (layout, tuple(item.cache_handle for item in items))
        return layout

    def commit_batch(self, layout: KVBatchLayout) -> None:
        layout, handles = self._settle(layout)
        for handle, length in zip(handles, layout.new_lengths):
            self._live(handle).committed_length += length

    def abort_batch(self, layout: KVBatchLayout) -> None:
        layout, handles = self._settle(layout)
        for handle, granted in zip(handles, layout.added_blocks):
            state = self._live(handle)
            if tuple(state.blocks[len(state.blocks) - len(granted):]) != granted:
                raise RuntimeError("blocks of an aborted batch were changed while in flight")
            del state.blocks[len(state.blocks) - len(granted):]
            self._free.extend(granted)

    def release(self, handle: CacheHandle) -> None:
        state = self._live(handle)
        if self._in_flight is not None and handle in self._in_flight[1]:
            raise RuntimeError("cannot release a handle while its batch is in flight")
        self._free.extend(state.blocks)
        del self._handles[handle]

    def _live(self, handle: CacheHandle) -> _HandleState:
        state = self._handles.get(handle)
        if state is None:
            raise ValueError("cache handle was never opened or was already released")
        return state

    def _needed_blocks(self, state: _HandleState, new_tokens: int) -> int:
        if new_tokens <= 0:
            raise ValueError("an item must write at least one token")
        total = math.ceil((state.committed_length + new_tokens) / self.block_size)
        return max(0, total - len(state.blocks))

    def _settle(self, layout: KVBatchLayout) -> tuple[PagedKVLayout, tuple[CacheHandle, ...]]:
        if self._in_flight is None or layout is not self._in_flight[0]:
            raise RuntimeError("layout does not match the in-flight batch")
        settled = self._in_flight
        self._in_flight = None
        return settled

"""Inverted runner core: the model owns the forward, the runner owns the batch.

The runner builds a :class:`BatchView` from a prepared batch, calls
``model.forward(view, attention, placement)`` once, samples from the returned
logits, and packages :class:`~infer_runtime.types.RunnerOutput`. Layer order,
MoE routing, normalization and rotary math live inside the model; paged KV
reads and writes live behind the :class:`AttentionBackend` the model calls.

Nothing in this module knows a model family, a layer, or a device count:
``Placement`` with ``tp_size=1`` makes every collective a no-op, so the
single-GPU path is the degenerate parallel path, not a branch of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ..paged_kv import PagedKVCacheManager, PagedKVLayout
from ..types import BatchItem, ItemOutput, ReadyBatch, RunnerOutput
from .placement import Placement
from .sampling import sample_tokens


@dataclass(frozen=True)
class BatchView:
    """Flat tensors for one mixed prefill/decode batch.

    ``T`` is the total number of new tokens across all ``S`` sequences in the
    batch; every tensor is flat over that axis unless noted. The model reads
    ``input_ids``, ``positions`` and ``sample_rows``; attention metadata is
    consumed through the :class:`AttentionBackend`, not directly.
    """

    input_ids: torch.Tensor    # [T] int64 token ids
    positions: torch.Tensor    # [T] int64 absolute positions
    sample_rows: torch.Tensor  # [n] int64 rows whose logits the runner samples
    slot_mapping: torch.Tensor  # [T] int64 pool row each new token writes
    block_tables: torch.Tensor  # [S, max_blocks] int32 physical blocks; -1 pads
    seq_lens: torch.Tensor      # [S] int32 valid KV length once this batch is written
    query_lens: torch.Tensor    # [S] int32 new tokens per sequence
    query_start: torch.Tensor   # [S] int64 where each sequence's rows begin in T


@dataclass(frozen=True)
class ForwardResult:
    """Logits for ``sample_rows``, possibly sharded across the TP group.

    ``vocab_shard`` is ``(shard_size, rank)`` when the lm_head is vocab-parallel
    and ``None`` when the result holds the full vocabulary. The runner samples
    from shards without gathering when the policy allows it.
    """

    logits: torch.Tensor
    vocab_shard: tuple[int, int] | None = None


class AttentionBackend(Protocol):
    """The only kernel seam: paged KV writes and reads for one layer."""

    def write_kv(self, layer: int, k: torch.Tensor, v: torch.Tensor,
                 slot_mapping: torch.Tensor) -> None:
        """Write [T, Hkv, D] keys and values into their granted pool slots."""
        ...

    def attend(self, layer: int, q: torch.Tensor, view: BatchView) -> torch.Tensor:
        """Attend [T, Hq, D] queries over paged history; return [T, Hq*D]."""
        ...


class Model(Protocol):
    """A model's entire forward pass over one mixed batch.

    The model owns layer order, MoE routing, rotary math and the language-model
    head. It calls ``attention.write_kv`` and ``attention.attend`` per
    attention layer, and returns logits for ``view.sample_rows``. Sharding and
    collectives are model-internal, expressed through ``placement``.
    """

    vocab_size: int

    def forward(self, view: BatchView, attention: AttentionBackend,
                placement: Placement) -> ForwardResult:
        ...


class ModelRunner:
    """Builds the batch view, runs one forward pass, samples, and packages output.

    Implements the ``ModelRunner`` contract from ``system_api.md``: the batch's
    ``kv_layout`` must come from the runner's own
    :class:`~infer_runtime.paged_kv.PagedKVCacheManager`, and one
    ``RunnerOutput`` item is returned per batch item with a sampled token only
    where ``sample_next_token`` is set.
    """

    def __init__(self, model: Model, manager: PagedKVCacheManager, placement: Placement):
        pool = manager.pool
        if pool.device != placement.device:
            raise ValueError("the KV pool must live on this placement rank's device")
        self.model = model
        self.manager = manager
        self.placement = placement
        self._attention: AttentionBackend | None = None

    def attach(self, attention: AttentionBackend) -> None:
        """Bind the kernel backend the model will call during ``forward``."""
        self._attention = attention

    @torch.inference_mode()
    def run(self, batch: ReadyBatch) -> RunnerOutput:
        items, layout = self._check_batch(batch)
        if self._attention is None:
            raise RuntimeError("no attention backend attached")
        view = build_batch_view(items, layout)
        result = self.model.forward(view, self._attention, self.placement)
        return self._sample(items, view, result)

    def _sample(
        self, items: tuple[BatchItem, ...], view: BatchView, result: ForwardResult
    ) -> RunnerOutput:
        outputs = [ItemOutput(request_id=item.request_id, sampled_token_id=None) for item in items]
        rows = [index for index, item in enumerate(items) if item.sample_next_token]
        if rows:
            if result.vocab_shard is not None:
                logits = self.placement.all_gather(result.logits, dim=-1)
            else:
                logits = result.logits
            tokens = sample_tokens(
                logits,
                [items[index].sampling for index in rows],
                [items[index].request_id for index in rows],
                [items[index].context_length_before for index in rows],
            )
            for index, token in zip(rows, tokens):
                outputs[index] = ItemOutput(
                    request_id=items[index].request_id, sampled_token_id=token
                )
        return RunnerOutput(items=tuple(outputs))

    def _check_batch(self, batch: ReadyBatch) -> tuple[tuple[BatchItem, ...], PagedKVLayout]:
        if not isinstance(batch, ReadyBatch):
            raise TypeError("batch must be a ReadyBatch")
        layout = batch.kv_layout
        if not isinstance(layout, PagedKVLayout):
            raise TypeError("the runner requires the batch's kv_layout to be a PagedKVLayout")
        items = batch.items
        if not items:
            raise ValueError("cannot run an empty batch")
        if layout.block_tables.shape[0] != len(items):
            raise ValueError("the kv_layout does not match the batch items")
        if layout.new_lengths != tuple(len(item.input_ids) for item in items):
            raise ValueError("the kv_layout token counts do not match the batch items")
        if layout.slot_mapping.numel() != sum(len(item.input_ids) for item in items):
            raise ValueError("the kv_layout slot mapping does not cover every batch token")
        for item in items:
            for token_id in item.input_ids:
                if not 0 <= token_id < self.model.vocab_size:
                    raise ValueError(f"token id {token_id} is outside the model vocabulary")
        return items, layout


def build_batch_view(items: tuple[BatchItem, ...], layout: PagedKVLayout) -> BatchView:
    """Flatten one prepared batch into model-facing tensors."""
    device = layout.block_tables.device
    starts: list[int] = []
    flat_ids: list[int] = []
    positions: list[int] = []
    token_start = 0
    for item in items:
        new = len(item.input_ids)
        starts.append(token_start)
        flat_ids.extend(item.input_ids)
        positions.extend(range(item.context_length_before, item.context_length_before + new))
        token_start += new
    sample_rows = torch.tensor(
        [starts[index] + len(items[index].input_ids) - 1
         for index in range(len(items)) if items[index].sample_next_token],
        dtype=torch.int64, device=device,
    )
    return BatchView(
        input_ids=torch.tensor(flat_ids, dtype=torch.int64, device=device),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
        sample_rows=sample_rows,
        slot_mapping=layout.slot_mapping,
        block_tables=layout.block_tables,
        seq_lens=layout.seq_lens,
        query_lens=layout.num_new_tokens,
        query_start=torch.tensor(starts, dtype=torch.int64, device=device),
    )

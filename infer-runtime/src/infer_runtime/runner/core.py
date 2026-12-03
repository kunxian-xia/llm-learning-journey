"""Generic mixed-batch forward for dense decoder models over a paged KV pool.

The runner core knows only about flat token batches, block tables, causal masks
and the KV pool. Everything model-specific — projections, rotary embeddings,
normalization, the language-model head — lives behind :class:`DenseModelAdapter`.
``runner/qwen25.py`` binds Hugging Face Qwen2.5 weights to those hooks; other
full-attention dense models bind by implementing the same hooks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from ..paged_kv import PagedKVCacheManager, PagedKVLayout
from ..types import BatchItem, ItemOutput, ReadyBatch, RunnerOutput
from .sampling import sample_tokens


class DenseModelAdapter(Protocol):
    """Model-specific hooks the generic runner drives.

    All tensors are flat over the batch's tokens unless stated otherwise:
    ``T`` is the total number of new tokens in the batch, ``Hq``/``Hkv`` the
    query and key-value head counts and ``D`` the head dimension.
    """

    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    dtype: torch.dtype
    device: torch.device

    def embed(self, flat_ids: torch.Tensor) -> torch.Tensor:
        """[T] token ids -> [T, hidden] embeddings."""
        ...

    def rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[T] absolute positions -> (cos, sin), each [T, head_dim]."""
        ...

    def attention_input_norm(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        """[T, hidden] -> normalized input for this layer's attention."""
        ...

    def project_qkv(
        self, layer: int, normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """[T, hidden] -> q [T, Hq*D], k [T, Hkv*D], v [T, Hkv*D]."""
        ...

    def shape_qk(
        self, layer: int, q: torch.Tensor, k: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary embedding and any Q/K normalization.

        Receives q [T, Hq, D], k [T, Hkv, D] and per-token cos/sin [T, D];
        returns the same shapes ready for attention.
        """
        ...

    def attention_output(self, layer: int, attended: torch.Tensor) -> torch.Tensor:
        """[T, Hq*D] attention output per token -> [T, hidden] after o_proj."""
        ...

    def mlp_output(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        """[T, hidden] -> [T, hidden]; applies the post-attention norm and MLP."""
        ...

    def final_logits(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        """[n, hidden] final-layer hidden states -> [n, vocab] logits."""
        ...


@dataclass(frozen=True)
class _ItemView:
    """Flat-batch coordinates of one ReadyBatch item."""

    request_id: str
    sample: bool
    start: int  # context tokens already committed for this sequence
    new: int  # tokens this item writes
    tokens: slice  # rows of the flat token axis
    full_slots: torch.Tensor  # pool rows holding positions [0, start + new)


class PagedDenseRunner:
    """Runs mixed prefill and decode batches against one paged KV pool.

    Implements the ``ModelRunner`` contract from ``system_api.md``: one
    ``RunnerOutput`` item per ``ReadyBatch`` item, a sampled token only where
    ``sample_next_token`` is set. The batch's ``kv_layout`` must come from the
    runner's own :class:`~infer_runtime.paged_kv.PagedKVCacheManager`.
    """

    def __init__(self, adapter: DenseModelAdapter, manager: PagedKVCacheManager):
        if not isinstance(manager, PagedKVCacheManager):
            raise TypeError("manager must be a PagedKVCacheManager")
        pool = manager.pool
        if pool.dtype != adapter.dtype or pool.device != adapter.device:
            raise ValueError("the KV pool must share the model's dtype and device")
        geometry = pool.geometry
        if geometry.num_layers != adapter.num_layers:
            raise ValueError("the KV pool layer count does not match the model")
        if geometry.num_kv_heads != adapter.num_key_value_heads:
            raise ValueError("the KV pool head count does not match the model")
        if geometry.head_dim != adapter.head_dim:
            raise ValueError("the KV pool head dimension does not match the model")
        self.adapter = adapter
        self.manager = manager

    @torch.inference_mode()
    def run(self, batch: ReadyBatch) -> RunnerOutput:
        items, layout = self._check_batch(batch)
        adapter = self.adapter
        pool = self.manager.pool
        block_size = pool.geometry.block_size
        device = adapter.device

        flat_ids: list[int] = []
        views: list[_ItemView] = []
        token_start = 0
        offsets = torch.arange(block_size, device=device, dtype=torch.int64)
        for row, item in enumerate(items):
            new = len(item.input_ids)
            start = item.context_length_before
            length_after = start + new
            num_blocks = -(-length_after // block_size)
            table = layout.block_tables[row, :num_blocks].to(torch.int64)
            full_slots = (table.unsqueeze(1) * block_size + offsets).reshape(-1)[:length_after]
            views.append(_ItemView(
                request_id=item.request_id, sample=item.sample_next_token, start=start, new=new,
                tokens=slice(token_start, token_start + new), full_slots=full_slots,
            ))
            flat_ids.extend(item.input_ids)
            token_start += new
        total = token_start
        ids = torch.tensor(flat_ids, dtype=torch.int64, device=device)
        positions = torch.cat([
            torch.arange(view.start, view.start + view.new, device=device, dtype=torch.int64)
            for view in views
        ])

        hidden = adapter.embed(ids)
        cos, sin = adapter.rope(positions)
        q_heads = adapter.num_attention_heads
        kv_heads = adapter.num_key_value_heads
        head_dim = adapter.head_dim
        slot_mapping = layout.slot_mapping
        for layer in range(adapter.num_layers):
            normed = adapter.attention_input_norm(layer, hidden)
            projected_q, projected_k, projected_v = adapter.project_qkv(layer, normed)
            q = projected_q.view(total, q_heads, head_dim)
            k = projected_k.view(total, kv_heads, head_dim)
            v = projected_v.view(total, kv_heads, head_dim)
            q, k = adapter.shape_qk(layer, q, k, cos, sin)

            # Write this batch's K/V into the granted physical slots, then read
            # each item's full history (committed blocks plus these writes).
            pool_k = pool.k[layer].view(-1, kv_heads, head_dim)
            pool_v = pool.v[layer].view(-1, kv_heads, head_dim)
            pool_k.index_copy_(0, slot_mapping, k)
            pool_v.index_copy_(0, slot_mapping, v)
            attended = torch.empty(total, q_heads * head_dim, dtype=hidden.dtype, device=device)
            for view in views:
                out = F.scaled_dot_product_attention(
                    q[view.tokens].transpose(0, 1).unsqueeze(0),
                    pool_k.index_select(0, view.full_slots).transpose(0, 1).unsqueeze(0),
                    pool_v.index_select(0, view.full_slots).transpose(0, 1).unsqueeze(0),
                    attn_mask=self._item_mask(view, device),
                    is_causal=view.start == 0 and view.new > 1,
                    enable_gqa=True,
                )
                attended[view.tokens] = out.squeeze(0).transpose(0, 1).reshape(view.new, -1)
            hidden = hidden + adapter.attention_output(layer, attended)
            hidden = hidden + adapter.mlp_output(layer, hidden)
        return self._sample(items, views, hidden)

    @staticmethod
    def _item_mask(view: _ItemView, device: torch.device) -> torch.Tensor | None:
        """Causal mask for one item's new tokens over its full history.

        A decode step sees every key, and a fresh prefill can use SDPA's own
        causal path; only a continuation chunk needs an explicit mask.
        """
        if view.new == 1 or view.start == 0:
            return None
        key_positions = torch.arange(view.start + view.new, device=device)
        query_positions = torch.arange(view.start, view.start + view.new, device=device)
        return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)

    def _sample(
        self, items: tuple[BatchItem, ...], views: list[_ItemView], hidden: torch.Tensor
    ) -> RunnerOutput:
        outputs = [ItemOutput(request_id=item.request_id, sampled_token_id=None) for item in items]
        rows = [index for index, view in enumerate(views) if view.sample]
        if rows:
            selected = torch.tensor(
                [views[index].tokens.stop - 1 for index in rows],
                dtype=torch.int64, device=hidden.device,
            )
            logits = self.adapter.final_logits(hidden.index_select(0, selected))
            tokens = sample_tokens(
                logits,
                [items[index].sampling for index in rows],
                [items[index].request_id for index in rows],
                [items[index].context_length_before for index in rows],
            )
            for index, token in zip(rows, tokens):
                outputs[index] = ItemOutput(request_id=items[index].request_id, sampled_token_id=token)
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
                if not 0 <= token_id < self.adapter.vocab_size:
                    raise ValueError(f"token id {token_id} is outside the model vocabulary")
        return items, layout

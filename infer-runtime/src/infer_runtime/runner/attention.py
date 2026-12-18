"""Reference attention backend: per-item gather plus SDPA.

Correctness-first implementation of the :class:`~infer_runtime.runner.core.AttentionBackend`
contract. Each item's history is gathered from the paged pool via its block
table and attended with ``F.scaled_dot_product_attention``. A fused paged
attention kernel (FlashInfer or Triton) replaces this class without touching
the model or the runner: it consumes the same ``slot_mapping`` and
``BatchView``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..paged_kv import KVPool, map_positions_to_slots
from .core import BatchView


class ReferenceSDPA:
    """Gather each item's history out of the pool, then run SDPA per item."""

    def __init__(self, pool: KVPool):
        self.pool = pool
        self._block_size = pool.geometry.block_size

    def write_kv(self, layer: int, k: torch.Tensor, v: torch.Tensor,
                 slot_mapping: torch.Tensor) -> None:
        """Scatter [T, Hkv, D] keys and values into their granted pool rows."""
        kv_heads = self.pool.geometry.num_kv_heads
        head_dim = self.pool.geometry.head_dim
        pool_k = self.pool.k[layer].view(-1, kv_heads, head_dim)
        pool_v = self.pool.v[layer].view(-1, kv_heads, head_dim)
        pool_k.index_copy_(0, slot_mapping, k)
        pool_v.index_copy_(0, slot_mapping, v)

    def attend(self, layer: int, q: torch.Tensor, view: BatchView) -> torch.Tensor:
        """Attend the flat queries over each item's paged history.

        ``q`` is [T, Hq, D]; returns [T, Hq*D]. Fresh prefills use SDPA's causal
        path, decode steps see all keys, and continuation chunks use an explicit
        mask aligned to their positions.
        """
        kv_heads = self.pool.geometry.num_kv_heads
        head_dim = self.pool.geometry.head_dim
        block_size = self._block_size
        pool_k = self.pool.k[layer].view(-1, kv_heads, head_dim)
        pool_v = self.pool.v[layer].view(-1, kv_heads, head_dim)

        attended = torch.empty(
            q.shape[0], q.shape[1] * q.shape[2], dtype=q.dtype, device=q.device
        )
        block_tables = view.block_tables.to(torch.int64)
        for row in range(view.query_lens.shape[0]):
            start = int(view.query_start[row])
            new = int(view.query_lens[row])
            history = int(view.seq_lens[row]) - new
            query = q[start : start + new]
            if history == 0 and new > 1:
                out = F.scaled_dot_product_attention(
                    query.transpose(0, 1).unsqueeze(0),
                    _gather_history(pool_k, block_tables[row], history + new, block_size),
                    _gather_history(pool_v, block_tables[row], history + new, block_size),
                    is_causal=True,
                    enable_gqa=True,
                ).squeeze(0).transpose(0, 1).reshape(new, -1)
            elif new == 1:
                out = F.scaled_dot_product_attention(
                    query.transpose(0, 1).unsqueeze(0),
                    _gather_history(pool_k, block_tables[row], history + 1, block_size),
                    _gather_history(pool_v, block_tables[row], history + 1, block_size),
                    enable_gqa=True,
                ).squeeze(0).transpose(0, 1).reshape(new, -1)
            else:
                mask = _continuation_mask(history, new, q.device)
                out = F.scaled_dot_product_attention(
                    query.transpose(0, 1).unsqueeze(0),
                    _gather_history(pool_k, block_tables[row], history + new, block_size),
                    _gather_history(pool_v, block_tables[row], history + new, block_size),
                    attn_mask=mask,
                    enable_gqa=True,
                ).squeeze(0).transpose(0, 1).reshape(new, -1)
            attended[start : start + new] = out
        return attended


def _gather_history(
    pool: torch.Tensor, table_row: torch.Tensor, length: int, block_size: int
) -> torch.Tensor:
    """[num_blocks, block_size, Hkv, D] pool -> [1, Hkv, length, D] flat history.

    Gathers the sequence's first ``length`` logical positions, so the logical
    positions are simply 0..length-1 and the shared mapping turns them into
    physical slots via the block table.
    """
    num_blocks = -(-length // block_size)
    positions = torch.arange(length, device=pool.device, dtype=torch.int64)
    slots = map_positions_to_slots(table_row[:num_blocks], positions, block_size)
    return pool.index_select(0, slots).transpose(0, 1).unsqueeze(0)


def _continuation_mask(history: int, new: int, device: torch.device) -> torch.Tensor:
    """Causal mask for a chunk continuing an existing history."""
    key_positions = torch.arange(history + new, device=device)
    query_positions = torch.arange(history, history + new, device=device)
    return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)

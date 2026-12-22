"""Fused Triton paged attention for ragged mixed prefill/decode batches.

One kernel serves every phase a batch item can be in. The causal rule
``key_pos <= positions[t]`` over absolute positions, guarded by
``key_pos < seq_lens[s]``, is all the masking there is: a fresh prefill, a
decode step and a chunked continuation differ only in the values of those two
tensors, so the kernel needs no phase flag. This is what makes the ragged
batch cheap — the flat token axis is tiled without regard for where one
request ends and the next begins, and each program tile is bounded by the
position of its own last query row.

The class implements the :class:`~infer_runtime.runner.core.AttentionBackend`
contract: ``attach`` it to a
:class:`~infer_runtime.runner.core.ModelRunner` and the model calls it per
attention layer exactly as it calls :class:`ReferenceSDPA`, which doubles as
the correctness oracle in the tests.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..paged_kv import KVPool
from .core import BatchView


@triton.jit
def _paged_attention_kernel(
    # fmt: off
    Q, Out,
    K, V,                        # pool layer views [blocks, block_size, kv_heads, head_dim]
    block_tables, seq_lens, query_lens, query_start, positions,
    stride_qt, stride_qh, stride_qd,
    stride_ot, stride_oh, stride_od,
    stride_kb, stride_ko, stride_kh, stride_kd,
    stride_vb, stride_vo, stride_vh, stride_vd,
    stride_bt,
    scale,
    block_size,
    GROUP: tl.constexpr,         # Hq // Hkv, GQA group size
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    # fmt: on
):
    tile = tl.program_id(0)   # query tile within this sequence's new tokens
    seq = tl.program_id(1)
    head = tl.program_id(2)   # query head

    new_tokens = tl.load(query_lens + seq)
    first_row = tile * BLOCK_M
    if first_row >= new_tokens:
        return
    kv_len = tl.load(seq_lens + seq)
    history = kv_len - new_tokens

    # Query rows: flat [T] slice [query_start + first_row, +BLOCK_M), valid up
    # to the sequence's new-token count. Padded rows load position 0, so they
    # attend to key 0 harmlessly and are never stored.
    rows = tl.load(query_start + seq) + first_row + tl.arange(0, BLOCK_M)
    row_ok = tl.arange(0, BLOCK_M) < new_tokens - first_row
    q_pos = tl.load(positions + rows, mask=row_ok, other=0)
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        Q + rows[:, None] * stride_qt + head * stride_qh + d[None, :] * stride_qd,
        mask=row_ok[:, None], other=0.0,
    )

    # The last query row of this tile sits at absolute position
    # history + min(new_tokens, (tile+1)*BLOCK_M) - 1, so keys beyond that are
    # invisible to every row here: cap the KV loop, as the causal branch of a
    # dense flash kernel caps its key-tile count.
    kv_bound = history + tl.minimum(new_tokens, (tile + 1) * BLOCK_M)
    n_kv_tiles = tl.cdiv(kv_bound, BLOCK_N)

    # Online softmax state, one entry per query row: m is the running max of
    # all scores seen so far (so every exp() argument stays <= 0 and cannot
    # overflow), l is the running softmax denominator and o the running
    # numerator. The final attention output of each row is simply o / l, so
    # l and o stream the two passes of an offline softmax (max, then the sum)
    # into a single sweep over the KV tiles: each score is used once and then
    # discarded, which is what lets the pool be read through the block table
    # tile by tile instead of being gathered into a contiguous buffer.
    m = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l = tl.zeros((BLOCK_M,), dtype=tl.float32)
    o = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    kv_head = head // GROUP
    key_offsets = tl.arange(0, BLOCK_N)

    for j in range(n_kv_tiles):
        key_pos = j * BLOCK_N + key_offsets
        key_ok = key_pos < kv_bound
        # Keys below kv_bound are within seq_len, so their block-table entries
        # are real block ids -- never the -1 padding past the table's end.
        block_ids = tl.load(block_tables + seq * stride_bt + key_pos // block_size,
                            mask=key_ok, other=0)
        kv_offsets = (block_ids.to(tl.int64)[:, None] * stride_kb
                      + (key_pos % block_size).to(tl.int64)[:, None] * stride_ko
                      + kv_head * stride_kh
                      + d[None, :] * stride_kd)
        k = tl.load(K + kv_offsets, mask=key_ok[:, None], other=0.0)
        v_offsets = (block_ids.to(tl.int64)[:, None] * stride_vb
                     + (key_pos % block_size).to(tl.int64)[:, None] * stride_vo
                     + kv_head * stride_vh
                     + d[None, :] * stride_vd)
        v = tl.load(V + v_offsets, mask=key_ok[:, None], other=0.0)

        # fp32 queries and keys would otherwise meet TF32 tensor cores, whose
        # ~10-bit mantissa shows up as ~1e-3 error against the fp32 reference.
        # "ieee" is a no-op for fp16/bf16 inputs, which use their own paths.
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32,
                         input_precision="ieee") * scale
        visible = key_ok[None, :] & (key_pos[None, :] <= q_pos[:, None])
        scores = tl.where(visible, scores, float("-inf"))

        # Online softmax recurrence (FlashAttention, Dao et al.): fold this
        # tile's scores into the running (m, l, o). A late-arriving larger
        # max m_new shifts every past contribution by exp(m - m_new); alpha
        # applies that one scalar correction to the accumulated l and o, so
        # the past is rescaled in O(1) instead of being revisited. This is
        # exact softmax, not an approximation -- only the order in which the
        # per-key terms are accumulated differs from the offline formula.
        m_new = tl.maximum(m, tl.max(scores, 1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(scores - m_new[:, None])
        l = l * alpha + tl.sum(p, 1)
        o = o * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32,
                                        input_precision="ieee")
        m = m_new

    # The normalization the whole recurrence built toward: o / l is the row's
    # softmax output, sum of exp(s - m) * v divided by sum of exp(s - m).
    # Every row (padded ones included) sees at least key 0, so l > 0 here.
    out = (o / l[:, None]).to(Out.dtype.element_ty)
    tl.store(
        Out + rows[:, None] * stride_ot + head * stride_oh + d[None, :] * stride_od,
        out, mask=row_ok[:, None],
    )


class TritonPagedAttention:
    """Fused attention backend over one :class:`~infer_runtime.paged_kv.KVPool`.

    ``write_kv`` keeps the reference scatter; the win is in ``attend``, which
    replaces the per-item gather-plus-SDPA loop with one kernel launch over
    the whole ragged batch. GQA is handled by gridding over query heads and
    dividing by the group size to find the KV head.
    """

    def __init__(self, pool: KVPool, block_m: int = 16, block_n: int = 16,
                 num_warps: int = 4):
        geometry = pool.geometry
        if block_m < 16 or block_n < 16:
            raise ValueError("tl.dot requires BLOCK_M and BLOCK_N of at least 16")
        if geometry.head_dim < 16:
            raise ValueError("tl.dot requires a head dimension of at least 16")
        if geometry.num_blocks * geometry.block_size >= 2**31:
            raise ValueError("pool too large for int32 slot arithmetic")
        self.pool = pool
        self._block_m = block_m
        self._block_n = block_n
        self._num_warps = num_warps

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
        """Attend flat [T, Hq, D] queries over paged history; return [T, Hq*D]."""
        geometry = self.pool.geometry
        total, num_heads, head_dim = q.shape
        if head_dim != geometry.head_dim:
            raise ValueError("query head dim does not match the pool geometry")
        group, remainder = divmod(num_heads, geometry.num_kv_heads)
        if remainder != 0:
            raise ValueError("query heads must be a multiple of the KV heads")
        num_seqs = view.seq_lens.shape[0]
        if view.block_tables.stride(1) != 1:
            raise ValueError("block_tables rows must be contiguous")
        out = torch.empty(total, num_heads, head_dim, dtype=q.dtype, device=q.device)

        k_pool = self.pool.k[layer]
        v_pool = self.pool.v[layer]
        max_new = int(view.query_lens.max())
        grid = (triton.cdiv(max_new, self._block_m), num_seqs, num_heads)
        _paged_attention_kernel[grid](
            # fmt: off
            q, out,
            k_pool, v_pool,
            view.block_tables, view.seq_lens, view.query_lens,
            view.query_start, view.positions,
            q.stride(0), q.stride(1), q.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2), k_pool.stride(3),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2), v_pool.stride(3),
            view.block_tables.stride(0),
            head_dim ** -0.5,
            self.pool.geometry.block_size,
            GROUP=group,
            HEAD_DIM=head_dim,
            BLOCK_M=self._block_m,
            BLOCK_N=self._block_n,
            num_warps=self._num_warps,
            # fmt: on
        )
        return out.reshape(total, num_heads * head_dim)

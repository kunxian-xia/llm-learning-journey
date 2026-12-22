"""Tensor-parallel Qwen2.5: this rank's slice of every weight and head.

``Qwen25TPModel`` runs the same layer walk as :class:`Qwen25Model` over a shard
built by :func:`build_tp_shard`. PyTorch ``Linear.weight`` is
``[out_features, in_features]``, so the standard TP splits read as follows in
torch terms:

- q/k/v_proj: split the **output** features (rows) — each rank owns a slice of
  attention heads and its projection emits only those heads.
- o_proj: split the **input** features (columns) — each rank consumes only its
  attended heads and emits the full hidden size as a partial sum.
- gate/up_proj: split outputs (rows); down_proj: split inputs (columns). Each
  MLP block ends in a partial sum.
- lm_head: split outputs (rows) — each rank returns a vocabulary shard.

Only three places in the forward differ from single GPU — the projections
produce this rank's head slice, two ``all_reduce`` points combine partial sums
(after o_proj and after each MLP), and the language-model head returns a vocab
shard via ``ForwardResult.vocab_shard``. The attention backend, KV writes and
everything else are the parent's code path.
"""

from __future__ import annotations

import torch
from transformers import Qwen2ForCausalLM

from .core import AttentionBackend, BatchView, ForwardResult
from .placement import Placement
from .qwen25 import Qwen25Model, _rotate_half


def _row_slice(
    linear: torch.nn.Linear, rank: int, world: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """This rank's rows of ``linear.weight`` (and matching bias), source untouched.

    A bias is per output feature, so it splits by rows with the weight.
    Qwen2.5 attention carries biases on q/k/v by default; MLPs do not.
    """
    rows = linear.weight.shape[0]
    if rows % world != 0:
        raise ValueError(f"cannot split {rows} output features by {world} ranks")
    step = rows // world
    weight = linear.weight.data[rank * step:(rank + 1) * step]
    bias = linear.bias.data[rank * step:(rank + 1) * step] if linear.bias is not None else None
    return weight, bias


def _col_slice(linear: torch.nn.Linear, rank: int, world: int) -> torch.Tensor:
    """This rank's columns of ``linear.weight``, source untouched.

    A column-split layer's bias is per output feature and would be added by
    every rank, double-counting under the all-reduce. Qwen2.5's column-split
    projections carry no bias, so a nonzero one raises instead of silently
    corrupting the sum.
    """
    if linear.bias is not None and linear.bias.data.abs().sum() != 0:
        raise ValueError("column-split with bias is not supported by this sharding")
    cols = linear.weight.shape[1]
    if cols % world != 0:
        raise ValueError(f"cannot split {cols} input features by {world} ranks")
    step = cols // world
    return linear.weight.data[:, rank * step:(rank + 1) * step]


def _assign_linear(
    target: torch.nn.Linear, weight: torch.Tensor, device: torch.device, dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> None:
    """Install a sliced weight (and matching bias) into a fresh module."""
    target.weight = torch.nn.Parameter(weight.to(device=device, dtype=dtype), requires_grad=False)
    if bias is None:
        target.bias = None
    else:
        target.bias = torch.nn.Parameter(bias.to(device=device, dtype=dtype), requires_grad=False)


def _move_whole(
    target: torch.nn.Module, source: torch.nn.Module, device: torch.device, dtype: torch.dtype
) -> None:
    """Materialize a duplicated (un-sharded) module from meta onto ``device``.

    Norms and the embedding are identical on every rank, so each takes its
    whole tensors from the source rather than a slice.
    """
    target.to_empty(device=device)
    with torch.no_grad():
        for name, parameter in target.named_parameters():
            parameter.data = source.get_parameter(name).data.to(device=device, dtype=dtype)
    _move_buffers(target, source, device, dtype)


def _move_buffers(
    target: torch.nn.Module, source: torch.nn.Module, device: torch.device, dtype: torch.dtype
) -> None:
    """Materialize a module's non-parameter buffers (e.g. rotary inv_freq).

    Meta construction leaves buffers like ``rotary_emb.inv_freq`` empty, and
    they are never part of ``named_parameters``, so parameter movers miss them.
    """
    with torch.no_grad():
        for name, buffer in target.named_buffers(recurse=True):
            source_buffer = source.get_buffer(name)
            new_buffer = source_buffer.to(device=device, dtype=dtype)
            # Non-persistent buffers must stay non-persistent or they enter the
            # state dict; register preserves the original flag.
            persistent = name not in target._non_persistent_buffers_set
            target.register_buffer(name, new_buffer, persistent=persistent)


def build_tp_shard(
    full_model: Qwen2ForCausalLM, rank: int, world: int,
    device: torch.device | None = None, dtype: torch.dtype | None = None,
) -> Qwen2ForCausalLM:
    """Build rank ``rank``'s TP shard from ``full_model`` without mutating it.

    The shard is constructed on the meta device, so no throwaway full model is
    ever allocated; every real tensor it owns is then an explicit transfer
    from the source — a slice for sharded projections, the whole tensor for
    duplicated modules (norms, embedding). The source model is only read,
    never overwritten, so one CPU-resident checkpoint can build every rank:
    each rank pays one ``full/world`` host-to-device transfer and the full
    weights never exist on the shard device.

    ``device``/``dtype`` default to the source model's; pass a CUDA device to
    build a GPU shard from a CPU-resident checkpoint.
    """
    if not isinstance(full_model, Qwen2ForCausalLM):
        raise TypeError("full_model must be a Transformers Qwen2ForCausalLM")
    if not 0 <= rank < world:
        raise ValueError("rank must be within [0, world)")
    parameter = next(full_model.parameters())
    device = parameter.device if device is None else device
    dtype = parameter.dtype if dtype is None else dtype

    with torch.device("meta"):
        shard = Qwen2ForCausalLM(full_model.config).eval()

    for block, source_block in zip(shard.model.layers, full_model.model.layers):
        attention, source_attention = block.self_attn, source_block.self_attn
        weight, bias = _row_slice(source_attention.q_proj, rank, world)
        _assign_linear(attention.q_proj, weight, device, dtype, bias)
        weight, bias = _row_slice(source_attention.k_proj, rank, world)
        _assign_linear(attention.k_proj, weight, device, dtype, bias)
        weight, bias = _row_slice(source_attention.v_proj, rank, world)
        _assign_linear(attention.v_proj, weight, device, dtype, bias)
        _assign_linear(attention.o_proj, _col_slice(source_attention.o_proj, rank, world),
                      device, dtype)
        weight, _ = _row_slice(source_block.mlp.gate_proj, rank, world)
        _assign_linear(block.mlp.gate_proj, weight, device, dtype)
        weight, _ = _row_slice(source_block.mlp.up_proj, rank, world)
        _assign_linear(block.mlp.up_proj, weight, device, dtype)
        _assign_linear(block.mlp.down_proj, _col_slice(source_block.mlp.down_proj, rank, world),
                      device, dtype)
        _move_whole(block.input_layernorm, source_block.input_layernorm, device, dtype)
        _move_whole(block.post_attention_layernorm, source_block.post_attention_layernorm,
                    device, dtype)
    _move_whole(shard.model.norm, full_model.model.norm, device, dtype)
    _move_whole(shard.model.embed_tokens, full_model.model.embed_tokens, device, dtype)
    # The rotary embedding owns non-parameter buffers (inv_freq) that meta
    # construction leaves empty; copy them from the source explicitly.
    _move_buffers(shard.model.rotary_emb, full_model.model.rotary_emb, device, dtype)
    weight, bias = _row_slice(full_model.lm_head, rank, world)
    _assign_linear(shard.lm_head, weight, device, dtype, bias)
    return shard.eval()


class Qwen25TPModel(Qwen25Model):
    """Qwen2.5 forward over this rank's tensor-parallel shard.

    Requires a shard built by :func:`build_tp_shard` for this rank and a
    placement whose ``tp_size`` equals the sharding world. Attention runs on
    this rank's head slice only; the two partial-sum points (o_proj and each
    MLP) are combined through ``placement.all_reduce``. The returned logits
    cover this rank's vocabulary shard only.
    """

    def __init__(self, model: Qwen2ForCausalLM, placement: Placement):
        super().__init__(model)
        self.q_heads = placement.shard(self.num_attention_heads)[0]
        self.kv_heads = placement.shard(self.num_key_value_heads)[0]
        # Meta-built shards keep module metadata (out_features) at full size,
        # so the pre-sharding check reads the actual weight rows.
        q_rows = model.model.layers[0].self_attn.q_proj.weight.shape[0]
        if self.head_dim * self.q_heads != q_rows:
            raise ValueError("model does not look pre-sharded for this placement")

    def forward(
        self, view: BatchView, attention: AttentionBackend, placement: Placement
    ) -> ForwardResult:
        """One mixed batch on this rank's shard; see :meth:`Qwen25Model.forward`.

        Shape glossary (T total new tokens, Hq/Hkv *local* head counts, D head
        dim, n sampling rows): projections yield [T, Hq*D] and [T, Hkv*D] of
        local heads; cos/sin stay [T, D] because rotary factors are per token,
        not per head. o_proj and the MLP each produce a partial [T, hidden]
        sum combined by ``all_reduce``. The head returns [n, vocab/tp].
        """
        hidden = self.model.model.embed_tokens(view.input_ids)  # [T, hidden_size]
        cos, sin = self._rope(view.positions)  # each [T, D]
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # [T, 1, D]: broadcast over heads
        q_heads = self.q_heads
        kv_heads = self.kv_heads
        head_dim = self.head_dim

        for layer_index in range(self.num_layers):
            block = self.model.model.layers[layer_index]
            attention_module = block.self_attn
            normed = block.input_layernorm(hidden)  # [T, hidden_size]
            # Local heads: [T, Hq_local * D] -> [T, Hq_local, D]; same for KV.
            projected_q = attention_module.q_proj(normed).view(-1, q_heads, head_dim)
            projected_k = attention_module.k_proj(normed).view(-1, kv_heads, head_dim)
            projected_v = attention_module.v_proj(normed).view(-1, kv_heads, head_dim)
            # Qwen2.5 has no Q/K normalization; rotary applies straight to both.
            rotated_q = projected_q * cos + _rotate_half(projected_q) * sin  # [T, Hq, D]
            rotated_k = projected_k * cos + _rotate_half(projected_k) * sin  # [T, Hkv, D]

            # KV writes land in this rank's pool shard at the shared slots.
            attention.write_kv(layer_index, rotated_k, projected_v, view.slot_mapping)
            attended = attention.attend(layer_index, rotated_q, view)  # [T, Hq*D]
            # Column-split o_proj consumed local heads and produced a partial
            # full-width sum; combine across ranks before the residual add.
            hidden = hidden + placement.all_reduce(attention_module.o_proj(attended))
            # gate/up rows then down columns: partial again, combined likewise.
            mlp = block.mlp(block.post_attention_layernorm(hidden))
            hidden = hidden + placement.all_reduce(mlp)

        sampled_hidden = hidden.index_select(0, view.sample_rows)  # [n, hidden_size]
        logits = self.model.lm_head(self.model.model.norm(sampled_hidden))
        if placement.tp_size > 1:
            return ForwardResult(logits=logits, vocab_shard=(logits.shape[-1], placement.rank))
        return ForwardResult(logits=logits)

"""Tensor-parallel Qwen2.5: this rank's slice of every weight and head.

``Qwen25TPModel`` runs the same layer walk as :class:`Qwen25Model` over a model
whose weights were already sharded at load time (:func:`shard_qwen25_for_tp`).
PyTorch ``Linear.weight`` is ``[out_features, in_features]``, so the standard
TP splits read as follows in torch terms:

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


def _split_rows(linear: torch.nn.Linear, rank: int, world: int) -> None:
    """Keep only this rank's output rows of ``weight`` (e.g. its heads).

    A bias is per output feature, so it splits by rows with the weight.
    Qwen2.5 attention carries biases on q/k/v by default; MLPs do not.
    """
    weight = linear.weight.data
    rows, _ = weight.shape
    if rows % world != 0:
        raise ValueError(f"cannot split {rows} output features by {world} ranks")
    step = rows // world
    linear.weight.data = weight[rank * step:(rank + 1) * step].clone()
    if linear.bias is not None:
        linear.bias.data = linear.bias.data[rank * step:(rank + 1) * step].clone()


def _split_cols(linear: torch.nn.Linear, rank: int, world: int) -> None:
    """Keep only this rank's input columns of ``weight`` (partial-sum layer).

    A bias would be added by every rank, so it must be zeroed on all but one
    or divided by ``world``; Qwen2.5 projections carry no bias, so this raises
    rather than silently double-counting one.
    """
    if linear.bias is not None:
        raise ValueError("column-split with bias is not supported by this sharding")
    weight = linear.weight.data
    _, cols = weight.shape
    if cols % world != 0:
        raise ValueError(f"cannot split {cols} input features by {world} ranks")
    step = cols // world
    linear.weight.data = weight[:, rank * step:(rank + 1) * step].clone()


def shard_qwen25_for_tp(model: Qwen2ForCausalLM, rank: int, world: int) -> None:
    """Shard one loaded model's weights in place for TP ``rank`` of ``world``.

    Row splits land on head boundaries because ``head_dim`` divides the slice;
    q and kv slice at different offsets when their head counts differ. The
    embedding stays duplicated (the residual stream and norms see the full
    hidden size on every rank), and only the head is split by vocabulary.

    Destructive: the caller's model loses every full weight. Use
    :func:`build_tp_shard` to keep the source model intact.
    """
    if not 0 <= rank < world:
        raise ValueError("rank must be within [0, world)")
    for block in model.model.layers:
        attention = block.self_attn
        _split_rows(attention.q_proj, rank, world)
        _split_rows(attention.k_proj, rank, world)
        _split_rows(attention.v_proj, rank, world)
        _split_cols(attention.o_proj, rank, world)
        _split_rows(block.mlp.gate_proj, rank, world)
        _split_rows(block.mlp.up_proj, rank, world)
        _split_cols(block.mlp.down_proj, rank, world)
    _split_rows(model.lm_head, rank, world)


def _row_slice(linear: torch.nn.Linear, rank: int, world: int) -> torch.Tensor:
    """This rank's rows of ``linear.weight`` without touching the module."""
    rows = linear.weight.shape[0]
    if rows % world != 0:
        raise ValueError(f"cannot split {rows} output features by {world} ranks")
    step = rows // world
    return linear.weight.data[rank * step:(rank + 1) * step]


def _col_slice(linear: torch.nn.Linear, rank: int, world: int) -> torch.Tensor:
    """This rank's columns of ``linear.weight`` without touching the module."""
    if linear.bias is not None:
        raise ValueError("column-split with bias is not supported by this sharding")
    cols = linear.weight.shape[1]
    if cols % world != 0:
        raise ValueError(f"cannot split {cols} input features by {world} ranks")
    step = cols // world
    return linear.weight.data[:, rank * step:(rank + 1) * step]


def _assign(linear: torch.nn.Linear, weight: torch.Tensor, device: torch.device,
            dtype: torch.dtype) -> None:
    """Install a sliced weight (and matching bias) into a fresh module."""
    linear.weight = torch.nn.Parameter(weight.to(device=device, dtype=dtype), requires_grad=False)
    if linear.bias is not None:
        linear.bias = torch.nn.Parameter(
            linear.bias.data.to(device=device, dtype=dtype), requires_grad=False
        )


def build_tp_shard(
    full_model: Qwen2ForCausalLM, rank: int, world: int,
    device: torch.device | None = None, dtype: torch.dtype | None = None,
) -> Qwen2ForCausalLM:
    """Build rank ``rank``'s TP shard from ``full_model`` without mutating it.

    Constructs a fresh model from the same config, then moves only this rank's
    slice of each weight to ``device`` (the caller's shard device, or the full
    model's own when omitted). The source model is only read — every slice is
    taken from its weights, never overwritten — so one CPU-resident checkpoint
    can build every rank: each rank pays one ``full/world`` host-to-device
    transfer and the full weights never exist on the device.

    Peak extra device memory is one shard. Splits match
    :func:`shard_qwen25_for_tp` exactly, so the two paths produce identical
    shards; ``build_tp_shard`` is the non-destructive loader and
    ``shard_qwen25_for_tp`` the in-place reducer for an already-resident model.
    """
    if not isinstance(full_model, Qwen2ForCausalLM):
        raise TypeError("full_model must be a Transformers Qwen2ForCausalLM")
    if not 0 <= rank < world:
        raise ValueError("rank must be within [0, world)")
    parameter = next(full_model.parameters())
    device = parameter.device if device is None else device
    dtype = parameter.dtype if dtype is None else dtype

    # Build the shard on the meta device so no throwaway full model is ever
    # allocated, then materialize only the real parameters below: every tensor
    # the shard owns is an explicit transfer from the source (slice or whole).
    with torch.device("meta"):
        shard = Qwen2ForCausalLM(full_model.config).eval()

    for block, source_block in zip(shard.model.layers, full_model.model.layers):
        attention, source_attention = block.self_attn, source_block.self_attn
        _assign(attention.q_proj, _row_slice(source_attention.q_proj, rank, world), device, dtype)
        _assign(attention.k_proj, _row_slice(source_attention.k_proj, rank, world), device, dtype)
        _assign(attention.v_proj, _row_slice(source_attention.v_proj, rank, world), device, dtype)
        _assign(attention.o_proj, _col_slice(source_attention.o_proj, rank, world), device, dtype)
        _assign(block.mlp.gate_proj, _row_slice(source_block.mlp.gate_proj, rank, world),
                device, dtype)
        _assign(block.mlp.up_proj, _row_slice(source_block.mlp.up_proj, rank, world),
                device, dtype)
        _assign(block.mlp.down_proj, _col_slice(source_block.mlp.down_proj, rank, world),
                device, dtype)
        _move(block.input_layernorm, source_block.input_layernorm, device, dtype)
        _move(block.post_attention_layernorm, source_block.post_attention_layernorm,
              device, dtype)
    _move(shard.model.norm, full_model.model.norm, device, dtype)
    _move(shard.model.embed_tokens, full_model.model.embed_tokens, device, dtype)
    _assign(shard.lm_head, _row_slice(full_model.lm_head, rank, world), device, dtype)
    return shard.eval()


def _move(
    target: torch.nn.Module, source: torch.nn.Module, device: torch.device, dtype: torch.dtype
) -> None:
    """Materialize a duplicated (un-sharded) module from meta onto ``device``."""
    target.to_empty(device=device)
    with torch.no_grad():
        for name, parameter in target.named_parameters():
            source_parameter = source.get_parameter(name)
            parameter.data = source_parameter.data.to(device=device, dtype=dtype)


class Qwen25TPModel(Qwen25Model):
    """Qwen2.5 forward over this rank's tensor-parallel shard.

    Requires a model already sharded by :func:`shard_qwen25_for_tp` and a
    placement whose ``tp_size`` equals the sharding world. Attention runs on
    this rank's head slice only; the two partial-sum points (o_proj and each
    MLP) are combined through ``placement.all_reduce``. The returned logits
    cover this rank's vocabulary shard only.
    """

    def __init__(self, model: Qwen2ForCausalLM, placement: Placement):
        super().__init__(model)
        self.q_heads = placement.shard(self.num_attention_heads)[0]
        self.kv_heads = placement.shard(self.num_key_value_heads)[0]
        # Slicing weight.data leaves the module's out_features metadata stale,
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

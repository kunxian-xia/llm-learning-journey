"""Qwen2.5 model for the inverted runner: the whole forward pass lives here.

The tested layer walk from the earlier hook adapter moved into
:meth:`Qwen25Model.forward` nearly verbatim: embedding, per-layer norms,
projections, rotary embedding, the attention backend calls, the MLP and the
final head are all model-owned. All Qwen2.5 text checkpoints share
``Qwen2ForCausalLM``, so the same class serves 0.5B through 7B and beyond.
"""

from __future__ import annotations

import torch
from transformers import Qwen2ForCausalLM

from ..paged_kv import KVPoolGeometry, PagedKVCacheManager, allocate_kv_pool
from .attention import ReferenceSDPA
from .core import AttentionBackend, BatchView, ForwardResult, ModelRunner
from .placement import Placement


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Qwen25Model:
    """Full forward over a loaded ``Qwen2ForCausalLM`` on this rank's shard."""

    def __init__(self, model: Qwen2ForCausalLM):
        if not isinstance(model, Qwen2ForCausalLM):
            raise TypeError("model must be a Transformers Qwen2ForCausalLM")
        if any(layer_type != "full_attention" for layer_type in model.config.layer_types):
            raise ValueError("only full-attention Qwen2.5 configurations are supported")
        self.model = model.eval()
        config = model.config
        self.vocab_size = int(config.vocab_size)
        self.num_layers = int(config.num_hidden_layers)
        self.num_attention_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.head_dim = int(model.model.layers[0].self_attn.head_dim)
        self.hidden_size = int(config.hidden_size)
        self.dtype = next(model.parameters()).dtype
        self.device = next(model.parameters()).device

    def forward(
        self, view: BatchView, attention: AttentionBackend, placement: Placement
    ) -> ForwardResult:
        # Single-GPU placement: every collective below is a no-op today. A TP
        # variant overrides the projection sharding and adds all_reduce calls
        # without changing this method's structure.
        hidden = self.model.model.embed_tokens(view.input_ids)
        cos, sin = self._rope(view.positions)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # broadcast over heads
        kv_heads = self.num_key_value_heads
        q_heads = self.num_attention_heads
        head_dim = self.head_dim

        for layer_index in range(self.num_layers):
            block = self.model.model.layers[layer_index]
            attention_module = block.self_attn
            normed = block.input_layernorm(hidden)
            projected_q = attention_module.q_proj(normed).view(-1, q_heads, head_dim)
            projected_k = attention_module.k_proj(normed).view(-1, kv_heads, head_dim)
            projected_v = attention_module.v_proj(normed).view(-1, kv_heads, head_dim)
            # Qwen2.5 has no Q/K normalization; rotary applies straight to both.
            rotated_q = projected_q * cos + _rotate_half(projected_q) * sin
            rotated_k = projected_k * cos + _rotate_half(projected_k) * sin

            attention.write_kv(layer_index, rotated_k, projected_v, view.slot_mapping)
            attended = attention.attend(layer_index, rotated_q, view)
            hidden = hidden + attention_module.o_proj(attended)
            hidden = hidden + block.mlp(block.post_attention_layernorm(hidden))

        sampled_hidden = hidden.index_select(0, view.sample_rows)
        logits = self.model.lm_head(self.model.model.norm(sampled_hidden))
        return ForwardResult(logits=logits)

    def _rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The rotary embedding reads only the dtype and device of its first
        # argument; a scratch tensor keeps the flat-positions interface.
        scratch = torch.zeros(
            (1, positions.numel(), self.hidden_size), device=self.device, dtype=self.dtype
        )
        cos, sin = self.model.model.rotary_emb(scratch, positions.unsqueeze(0))
        return cos.squeeze(0).to(self.dtype), sin.squeeze(0).to(self.dtype)


def validate_qwen25_pool(model: Qwen2ForCausalLM, pool) -> None:
    """Raise unless the pool can hold this model's KV exactly.

    The factory checks this when it builds the pool; manual wire-ups call it
    directly. A pool with mismatched geometry would fail mid-forward or waste
    memory, so it is rejected up front.
    """
    if pool.dtype != next(model.parameters()).dtype:
        raise ValueError("the KV pool must share the model's dtype")
    if pool.device != next(model.parameters()).device:
        raise ValueError("the KV pool must share the model's device")
    geometry = pool.geometry
    if geometry.num_layers != int(model.config.num_hidden_layers):
        raise ValueError("the KV pool layer count does not match the model")
    if geometry.num_kv_heads != int(model.config.num_key_value_heads):
        raise ValueError("the KV pool head count does not match the model")
    if geometry.head_dim != int(model.model.layers[0].self_attn.head_dim):
        raise ValueError("the KV pool head dimension does not match the model")


def make_qwen25_runner(
    model: Qwen2ForCausalLM, num_blocks: int, block_size: int = 16
) -> ModelRunner:
    """Build a single-GPU runner: pool, reference backend, model, placement.

    ``num_blocks`` is the caller's memory budget: one block holds ``block_size``
    tokens of K and V for every layer.
    """
    if not isinstance(model, Qwen2ForCausalLM):
        raise TypeError("model must be a Transformers Qwen2ForCausalLM")
    parameter = next(model.parameters())
    geometry = KVPoolGeometry(
        num_layers=int(model.config.num_hidden_layers),
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=int(model.config.num_key_value_heads),
        head_dim=int(model.model.layers[0].self_attn.head_dim),
    )
    manager = PagedKVCacheManager(allocate_kv_pool(geometry, parameter.device, parameter.dtype))
    validate_qwen25_pool(model, manager.pool)
    placement = Placement(devices=(parameter.device,), tp_size=1)
    runner = ModelRunner(Qwen25Model(model), manager, placement)
    runner.attach(ReferenceSDPA(manager.pool))
    return runner

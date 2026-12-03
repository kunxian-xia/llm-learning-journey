"""Qwen2.5 binding for the generic paged dense runner.

The adapter exposes the loaded Hugging Face ``Qwen2ForCausalLM`` weights through
:class:`~infer_runtime.runner.core.DenseModelAdapter` hooks. All Qwen2.5 text
checkpoints share ``Qwen2ForCausalLM``, so the same adapter serves 0.5B through
7B and beyond. Other full-attention dense models implement the same hooks
directly instead of extending this class.
"""

from __future__ import annotations

import torch
from transformers import Qwen2ForCausalLM

from ..paged_kv import KVPoolGeometry, PagedKVCacheManager, allocate_kv_pool
from .core import PagedDenseRunner


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Qwen25PagedAdapter:
    """Dense-runner hooks over an already-loaded ``Qwen2ForCausalLM``."""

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

    def embed(self, flat_ids: torch.Tensor) -> torch.Tensor:
        return self.model.model.embed_tokens(flat_ids)

    def rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The rotary embedding reads only the dtype and device of its first
        # argument; a scratch tensor keeps the flat-positions interface.
        scratch = torch.zeros(
            (1, positions.numel(), self.hidden_size), device=self.device, dtype=self.dtype
        )
        cos, sin = self.model.model.rotary_emb(scratch, positions.unsqueeze(0))
        return cos.squeeze(0).to(self.dtype), sin.squeeze(0).to(self.dtype)

    def attention_input_norm(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.model.layers[layer].input_layernorm(hidden)

    def project_qkv(
        self, layer: int, normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention = self.model.model.layers[layer].self_attn
        return attention.q_proj(normed), attention.k_proj(normed), attention.v_proj(normed)

    def shape_qk(
        self, layer: int, q: torch.Tensor, k: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q [T, Hq, D], k [T, Hkv, D]; Qwen2.5 has no Q/K normalization.
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin

    def attention_output(self, layer: int, attended: torch.Tensor) -> torch.Tensor:
        return self.model.model.layers[layer].self_attn.o_proj(attended)

    def mlp_output(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        block = self.model.model.layers[layer]
        return block.mlp(block.post_attention_layernorm(hidden))

    def final_logits(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(self.model.model.norm(hidden_rows))


def make_qwen25_manager(
    model: Qwen2ForCausalLM, num_blocks: int, block_size: int = 16
) -> PagedKVCacheManager:
    """Build a paged KV manager whose pool matches a loaded model's geometry.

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
    return PagedKVCacheManager(allocate_kv_pool(geometry, parameter.device, parameter.dtype))


class Qwen25ModelRunner(PagedDenseRunner):
    """``ModelRunner`` for a loaded Qwen2.5 dense model over a paged KV pool."""

    def __init__(self, model: Qwen2ForCausalLM, manager: PagedKVCacheManager):
        super().__init__(Qwen25PagedAdapter(model), manager)

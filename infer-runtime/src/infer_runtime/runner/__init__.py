"""Batched model runners over the paged KV cache manager."""

from .attention import ReferenceSDPA
from .core import AttentionBackend, BatchView, ForwardResult, Model, ModelRunner
from .mini_tp import MiniTPGroup
from .placement import Placement
from .qwen25 import Qwen25Model, make_qwen25_runner
from .qwen25_tp import Qwen25TPModel, build_tp_shard
from .sampling import sample_tokens

try:
    # Triton exists only where torch ships a CUDA build; without it the
    # package still imports and the SDPA reference backend serves attention.
    from .attention_triton import TritonPagedAttention
except ModuleNotFoundError:
    TritonPagedAttention = None  # type: ignore[assignment]

__all__ = [
    "AttentionBackend",
    "BatchView",
    "ForwardResult",
    "MiniTPGroup",
    "Model",
    "ModelRunner",
    "Placement",
    "Qwen25Model",
    "Qwen25TPModel",
    "ReferenceSDPA",
    "TritonPagedAttention",
    "build_tp_shard",
    "make_qwen25_runner",
    "sample_tokens",
]

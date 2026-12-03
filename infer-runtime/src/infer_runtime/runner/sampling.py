"""Per-request token sampling for batched model runners.

Each row of the logits gets its own :class:`~infer_runtime.types.SamplingConfig`.
Temperature 0 is greedy. Otherwise the row is scaled by its temperature, cut to
its top-k and top-p, renormalised, and one token is drawn from it.

A seeded request (``seed > 0``) draws from a generator derived from its seed, its
request id and the step it is on, so the same request produces the same tokens
whatever else shares its batch, and on any device. ``seed == 0`` leaves the draw to
PyTorch's global random generator.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch

from ..types import SamplingConfig


def _draw(config: SamplingConfig, request_id: str, step: int) -> float:
    """One uniform number in [0, 1) for a logits row."""
    if config.seed == 0:
        return torch.rand((), dtype=torch.float64).item()
    key = f"{config.seed}:{request_id}:{step}".encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (2**63)
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((), generator=generator, dtype=torch.float64).item()


def sample_tokens(
    logits: torch.Tensor,
    configs: Sequence[SamplingConfig],
    request_ids: Sequence[str],
    steps: Sequence[int],
) -> list[int]:
    """Choose one token id per logits row.

    ``request_ids`` and ``steps`` only matter for seeded rows: they pick that
    request's random stream for this step. Returns token ids in row order.
    """
    if logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError("logits must be a 2D tensor with at least one row")
    if not (len(configs) == len(request_ids) == len(steps) == logits.shape[0]):
        raise ValueError("one sampling config, request id and step is needed per logits row")
    for config in configs:
        if config.temperature < 0.0:
            raise ValueError("temperature must not be negative")
        if config.top_k < 0 or (config.top_k > 0 and config.top_k > logits.shape[1]):
            raise ValueError(f"top_k must be in [0, {logits.shape[1]}]")
        if not 0.0 < config.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
    scores = logits.detach().to(torch.float32)
    if not torch.isfinite(scores).all():
        raise ValueError("logits contain non-finite values")

    tokens = torch.empty(scores.shape[0], dtype=torch.long, device=scores.device)
    greedy = torch.tensor(
        [config.temperature == 0.0 for config in configs], dtype=torch.bool, device=scores.device
    )
    greedy_rows = greedy.nonzero(as_tuple=True)[0]
    if greedy_rows.numel():
        tokens[greedy_rows] = scores[greedy_rows].argmax(dim=-1)  # ties resolve to the lowest id

    rows = greedy.logical_not().nonzero(as_tuple=True)[0]
    if rows.numel():
        chosen = [configs[row] for row in rows.tolist()]
        scaled = scores[rows] / torch.tensor(
            [config.temperature for config in chosen], dtype=scores.dtype, device=scores.device
        ).unsqueeze(1)
        ordered = scaled.sort(dim=-1, descending=True)
        probs = ordered.values.softmax(dim=-1)
        rank = torch.arange(probs.shape[1], device=scores.device)
        top_k = torch.tensor([config.top_k for config in chosen], device=scores.device)
        removed = (top_k.unsqueeze(1) > 0) & (rank >= top_k.clamp(min=1).unsqueeze(1))
        # Nucleus rule: keep the smallest set whose cumulative probability reaches top_p,
        # measured on the full (pre-truncation) distribution.
        top_p = torch.tensor([config.top_p for config in chosen], device=scores.device)
        removed |= (probs.cumsum(dim=-1) - probs) > top_p.unsqueeze(1)
        probs = probs.masked_fill(removed, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        # Inverse-CDF over the kept tokens only; a removed token contributes no mass,
        # so no draw can land on it.
        kept_cumulative = probs.cumsum(dim=-1)
        uniform = torch.tensor(
            [_draw(configs[row], request_ids[row], steps[row]) for row in rows.tolist()],
            dtype=probs.dtype, device=scores.device,
        )
        position = torch.searchsorted(kept_cumulative, uniform.unsqueeze(1)).squeeze(1)
        position = position.clamp(max=probs.shape[1] - 1)
        tokens[rows] = ordered.indices.gather(1, position.unsqueeze(1)).squeeze(1)
    return tokens.tolist()

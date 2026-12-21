"""Placement: how one forward pass's work and weights are divided across devices.

The runner core builds one :class:`Placement` and hands the same object to the
model every step. ``tp_size=1`` (the default) makes every collective a no-op and
every shard the full tensor, so single-GPU code never branches on placement.

Only the model and the attention backend consume a placement; the runner passes
it through and never reads ``rank`` or ``tp_size`` itself. Pipeline-parallel and
data-parallel groups are deliberately absent: they would be additive fields with
defaults, added when those strategies are implemented.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _is_noop_process_group(group: object) -> bool:
    """True for torch.distributed's single-process default group."""
    return bool(group) and getattr(group, "rank", -1) >= 0


@dataclass(frozen=True)
class Placement:
    """Tensor and expert parallel geometry for one engine instance.

    ``tp_size`` shards attention heads, key-value heads and weight matrices
    across the TP group. ``ep_size`` (dividing ``tp_size``) shards a MoE layer's
    experts across ranks within that group. ``rank`` is this process's TP rank.
    """

    devices: tuple[torch.device, ...] = (torch.device("cuda"),)
    tp_size: int = 1
    ep_size: int = 1
    rank: int = 0
    # None until a distributed backend is attached; collectives are no-ops without one.
    process_group: object | None = None

    def __post_init__(self) -> None:
        if self.tp_size < 1:
            raise ValueError("tp_size must be at least 1")
        if self.ep_size < 1 or self.tp_size % self.ep_size != 0:
            raise ValueError("ep_size must divide tp_size")
        if not 0 <= self.rank < self.tp_size:
            raise ValueError("rank must be within [0, tp_size)")
        if self.tp_size > len(self.devices):
            raise ValueError("tp_size cannot exceed the number of devices")

    @property
    def device(self) -> torch.device:
        """The device this rank's shard lives on."""
        return self.devices[self.rank]

    @property
    def is_first(self) -> bool:
        """True on the rank that owns the first shard (samples and broadcasts)."""
        return self.rank == 0

    def shard(self, dim_size: int) -> tuple[int, int]:
        """Return ``(shard_size, offset)`` for this rank's split of ``dim_size``.

        Raises unless ``dim_size`` divides evenly by ``tp_size``: an uneven
        split is a configuration error, not something to pad silently.
        """
        if dim_size % self.tp_size != 0:
            raise ValueError(f"dimension {dim_size} does not divide by tp_size {self.tp_size}")
        shard_size = dim_size // self.tp_size
        return shard_size, shard_size * self.rank

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """Sum across the TP group. A no-op without a process group."""
        if self.process_group is None or self.tp_size == 1:
            return tensor
        group = self.process_group
        if hasattr(group, "all_reduce"):
            # Single-process fakes take this rank's id and do plain tensor math.
            group.all_reduce(self.rank, tensor)
            return tensor
        import torch.distributed

        torch.distributed.all_reduce(tensor, group=group)
        return tensor

    def all_gather(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Join TP shards along ``dim``. A no-op without a process group."""
        if self.process_group is None or self.tp_size == 1:
            return tensor
        group = self.process_group
        if hasattr(group, "all_gather"):
            return group.all_gather(self.rank, tensor, dim)
        import torch.distributed

        gathered = [torch.empty_like(tensor) for _ in range(self.tp_size)]
        torch.distributed.all_gather(gathered, tensor.contiguous(), group=group)
        return torch.cat(gathered, dim=dim)

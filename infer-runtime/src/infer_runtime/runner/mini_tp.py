"""Single-process tensor-parallel simulation for testing on one GPU.

:class:`MiniTPGroup` stands in for a torch.distributed process group with
real blocking semantics: each simulated rank runs in its own thread, and a
collective blocks its thread until every rank has contributed to that logical
step — then each thread receives the combined result in its own tensor. This
is what makes the simulation faithful: no rank ever continues computing with
an uncombined partial sum, exactly like real NCCL.

Ranks must call collectives in lockstep order (they do: the model's forward
is deterministic). Shards are keyed by logical step, not object identity. A
round that never completes fails after a timeout instead of deadlocking
silently, so a dropped rank is a loud test failure.

What this cannot cover, honestly: real NCCL wire behavior, per-process memory
isolation, and multi-device pools. The math it covers fully — TP correctness is
exactly "slices computed independently, recombined correctly."
"""

from __future__ import annotations

import threading

import torch


class _Round:
    """One logical collective step: a slot per rank plus a completion event."""

    def __init__(self, world: int):
        self.slots: list[torch.Tensor | None] = [None] * world
        self.done = threading.Event()


class MiniTPGroup:
    """Blocking collective stand-in combining every simulated rank's shard."""

    def __init__(self, world: int, timeout: float = 60.0):
        self.world = world
        self.timeout = timeout
        self._lock = threading.Lock()
        self._next_step = 0
        self._open: dict[int, _Round] = {}

    def all_reduce(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        """Block until every rank contributes; sum into ``tensor`` in place.

        The last rank to arrive combines; each thread then writes the sum into
        its own tensor, so no thread mutates another rank's storage.
        """
        shards = self._contribute(rank, tensor)
        total = shards[0].clone()
        for shard in shards[1:]:
            total = total + shard
        tensor.copy_(total)
        return tensor

    def all_gather(self, rank: int, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Block until every rank contributes; return the joined shards."""
        shards = self._contribute(rank, tensor)
        return torch.cat(shards, dim=dim)

    def _contribute(self, rank: int, tensor: torch.Tensor) -> list[torch.Tensor]:
        """File this rank's shard at its next open step and wait for the rest."""
        with self._lock:
            step = None
            for index, round_ in self._open.items():
                if round_.slots[rank] is None:
                    step = index
                    break
            if step is None:
                step = self._next_step
                self._next_step += 1
                self._open[step] = _Round(self.world)
            round_ = self._open[step]
            round_.slots[rank] = tensor
            complete = all(slot is not None for slot in round_.slots)
            if complete:
                del self._open[step]
        if complete:
            round_.done.set()
        elif not round_.done.wait(self.timeout):
            raise RuntimeError(
                f"mini TP group round {step} timed out: rank {rank} waited for "
                f"the other simulated ranks — are all ranks running in threads?"
            )
        return [slot for slot in round_.slots]

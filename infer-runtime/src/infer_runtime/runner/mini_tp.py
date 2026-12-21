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
    """One logical collective step: a slot per rank, a result, an event.

    ``result`` is set by the last-arriving rank, under the group lock, from
    shards that are guaranteed unmutated; waiters read it after ``done``.
    """

    def __init__(self, world: int):
        self.slots: list[torch.Tensor | None] = [None] * world
        self.result: torch.Tensor | None = None
        self.done = threading.Event()


class MiniTPGroup:
    """Blocking collective stand-in combining every simulated rank's shard.

    The combination happens entirely inside the collective, under the lock,
    into fresh storage: the last rank to arrive at a logical step computes the
    sum (or the concatenation) while every contributing tensor is guaranteed
    unmutated. Threads then receive only immutable results, so no thread can
    read another rank's storage mid-mutation. This mirrors real NCCL, where a
    collective's output is not visible until the collective completes.
    """

    def __init__(self, world: int, timeout: float = 60.0):
        self.world = world
        self.timeout = timeout
        self._lock = threading.Lock()
        self._next_step = 0
        self._open: dict[int, _Round] = {}

    def all_reduce(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        """Block until every rank contributes; return the group sum in place."""
        result = self._combine(
            rank, tensor, lambda shards: shards[0] + sum(shards[1:]),
        )
        tensor.copy_(result)
        return tensor

    def all_gather(self, rank: int, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Block until every rank contributes; return the joined shards."""
        return self._combine(
            rank, tensor.clone(), lambda shards: torch.cat(shards, dim=dim),
        )

    def _combine(self, rank: int, tensor: torch.Tensor, combine) -> torch.Tensor:
        """File this rank's shard and return the combined result for the step.

        The last-arriving rank combines under the lock (all shards then final,
        no thread can mutate them) and stores the result on the round; earlier
        arrivals wait on the round's event and read that stored result. Each
        rank must reach the collective in the same logical order, which the
        deterministic forward guarantees.
        """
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
            if all(slot is not None for slot in round_.slots):
                round_.result = combine([slot for slot in round_.slots])
                del self._open[step]
                round_.done.set()
        if not round_.done.wait(self.timeout):
            raise RuntimeError(
                f"mini TP group round {step} timed out: rank {rank} waited for "
                f"the other simulated ranks — are all ranks running in threads?"
            )
        return round_.result

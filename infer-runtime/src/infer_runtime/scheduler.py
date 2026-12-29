"""Scheduler core implementing the synchronous internal API from ``system_api.md``.

The scheduler owns the waiting queue and the running pool, selects candidate
work, and asks the KV cache manager to prepare each candidate batch. Batch
selection policy lives in :meth:`Scheduler.schedule`; it is internal to that
method and is not part of the API contract.
"""

import math
from dataclasses import dataclass, field

from .kv_cache import KVCacheManager
from .types import (
    BatchItem,
    Event,
    FinishedEvent,
    FinishReason,
    ReadyBatch,
    RequestId,
    RunnerOutput,
    RunningRequest,
    SchedulerConfig,
    ScheduleResult,
    TokenEvent,
    TokenizedRequest,
)


@dataclass
class _WaitingEntry:
    """A queued request plus its admission fairness bookkeeping."""

    request: TokenizedRequest
    arrival: int
    admission_bypasses: int = 0
    generated_token_ids: list[int] = field(default_factory=list)


@dataclass
class _Fairness:
    """Per-running-request fairness bookkeeping."""

    arrival: int
    batch_bypasses: int = 0


def _validate_config(config: SchedulerConfig) -> None:
    positive = {
        "max_batch_tokens": config.max_batch_tokens,
        "max_batch_seqs": config.max_batch_seqs,
        "max_prefill_chunk_tokens": config.max_prefill_chunk_tokens,
        "max_context_length": config.max_context_length,
        "max_admission_bypasses": config.max_admission_bypasses,
        "max_batch_bypasses": config.max_batch_bypasses,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if config.max_prefill_chunk_tokens > config.max_batch_tokens:
        raise ValueError("max_prefill_chunk_tokens must not exceed max_batch_tokens")
    if config.max_running_requests is not None and config.max_running_requests <= 0:
        raise ValueError("max_running_requests must be positive when set")


class Scheduler:
    """Owns the waiting queue and running pool and drives batch selection."""

    def __init__(self, config: SchedulerConfig, kv_cache_manager: KVCacheManager) -> None:
        _validate_config(config)
        self.config = config
        self.kv = kv_cache_manager
        self.waiting: list[_WaitingEntry] = []
        self.running: dict[RequestId, RunningRequest] = {}
        self._fairness: dict[RequestId, _Fairness] = {}
        self._in_flight: ReadyBatch | None = None
        self._protected_request_id: RequestId | None = None
        self._next_arrival = 0

    # ------------------------------------------------------------------
    # Internal API (called by the service layer or a scheduling loop)
    # ------------------------------------------------------------------

    def add_request(self, request: TokenizedRequest) -> None:
        if request.request_id in self.running or any(
            entry.request.request_id == request.request_id for entry in self.waiting
        ):
            raise ValueError(f"duplicate request id: {request.request_id!r}")
        if not request.prompt_token_ids:
            raise ValueError(f"request {request.request_id!r} has an empty prompt")
        if request.max_new_tokens <= 0:
            raise ValueError(f"request {request.request_id!r} has non-positive max_new_tokens")
        total_tokens = len(request.prompt_token_ids) + request.max_new_tokens
        if total_tokens > self.config.max_context_length:
            raise ValueError(
                f"request {request.request_id!r} needs {total_tokens} tokens, exceeding model context "
                f"limit {self.config.max_context_length}"
            )
        required_blocks = math.ceil(total_tokens / self.kv.block_size)
        if required_blocks > self.kv.total_blocks:
            raise ValueError(
                f"request {request.request_id!r} needs {required_blocks} KV blocks, exceeding the pool "
                f"capacity {self.kv.total_blocks}"
            )
        self.waiting.append(_WaitingEntry(request=request, arrival=self._next_arrival))
        self._next_arrival += 1

    def cancel(self, request_id: RequestId) -> list[Event]:
        for index, entry in enumerate(self.waiting):
            if entry.request.request_id == request_id:
                del self.waiting[index]
                return [FinishedEvent(request_id=request_id, reason="cancelled")]
        state = self.running.get(request_id)
        if state is None:
            raise ValueError(f"unknown request id: {request_id!r}")
        if self._in_flight is not None and any(
            item.request_id == request_id for item in self._in_flight.items
        ):
            state.cancel_requested = True
            return []
        if state.cancel_requested:
            return []  # already marked; its event arrives when it is reaped
        self._release_running(request_id)
        return [FinishedEvent(request_id=request_id, reason="cancelled")]

    def schedule(self) -> ScheduleResult:
        if self._in_flight is not None:
            raise RuntimeError("schedule() called while a previous batch is in flight")

        events: list[Event] = []
        events.extend(self._reap_cancelled())
        events.extend(self._drop_unrunnable())

        if self._protected_request_id is None:
            eligible, blocked_waiting = self._select_candidates()
        else:
            item = self._eligible_item(self._protected_request_id)
            eligible = [item] if item is not None else []
            blocked_waiting = self.waiting.copy()
        batch = self._build_batch(eligible, events)
        if batch is None:
            batch = self._recover_kv_capacity(eligible, events)
        self._accrue_bypasses(batch, eligible, blocked_waiting)
        if batch is not None:
            self._in_flight = batch
        return ScheduleResult(batch=batch, events=tuple(events))

    def complete(self, batch: ReadyBatch, output: RunnerOutput) -> list[Event]:
        self._require_in_flight(batch)
        sampled_by_id = {item.request_id: item.sampled_token_id for item in output.items}
        batch_ids = {item.request_id for item in batch.items}
        if len(output.items) != len(batch.items) or sampled_by_id.keys() != batch_ids:
            raise ValueError("runner output does not match the batch items")
        for item in batch.items:
            if (
                item.sample_next_token
                and sampled_by_id[item.request_id] is None
                and not self.running[item.request_id].cancel_requested
            ):
                raise ValueError(f"runner returned no token for sampling item {item.request_id!r}")
        self.kv.commit_batch(batch.kv_layout)
        self._in_flight = None

        events: list[Event] = []
        for item in batch.items:
            state = self.running.get(item.request_id)
            if state is None:  # defensive: cannot currently happen
                continue
            if state.cancel_requested:
                self._release_running(item.request_id)
                events.append(FinishedEvent(request_id=item.request_id, reason="cancelled"))
                continue
            sampled = sampled_by_id[item.request_id]
            if item.phase == "prefill":
                state.prefill_cursor += len(item.input_ids)
                if state.prefill_cursor == len(state.replay_input_ids or state.request.prompt_token_ids):
                    state.phase = "decode"
                    state.replay_input_ids = ()
            else:
                state.pending_decode_token_id = None
            if not item.sample_next_token:
                continue
            assert sampled is not None
            state.generated_token_ids.append(sampled)
            state.generated_token_count += 1
            finish = self._finish_reason(state, sampled)
            if finish is None:
                state.pending_decode_token_id = sampled
                events.append(TokenEvent(request_id=item.request_id, token_id=sampled))
                continue
            if finish != "stop_token":
                events.append(TokenEvent(request_id=item.request_id, token_id=sampled))
            self._release_running(item.request_id)
            events.append(FinishedEvent(request_id=item.request_id, reason=finish))
        return events

    def fail(self, batch: ReadyBatch, error: Exception) -> list[Event]:
        self._require_in_flight(batch)
        self.kv.abort_batch(batch.kv_layout)
        self._in_flight = None
        events: list[Event] = []
        for item in batch.items:
            state = self.running.get(item.request_id)
            reason = "cancelled" if state is not None and state.cancel_requested else "error"
            if state is not None:
                self._release_running(item.request_id)
            events.append(FinishedEvent(request_id=item.request_id, reason=reason))
        return events

    # ------------------------------------------------------------------
    # Batch selection
    # ------------------------------------------------------------------

    def _select_candidates(self) -> tuple[list[BatchItem], list[_WaitingEntry]]:
        """Order candidate work and admit selected waiting requests.

        Running requests bypass-boosted to ``max_batch_bypasses`` lead so their
        next operation can actually fit, followed by running requests in
        admission order, then boosted waiting requests, then waiting requests
        in arrival order. Waiting requests selected as candidates enter the
        running pool immediately; whether their item makes the final batch is
        decided later by budget and KV capacity.
        """
        cfg = self.config
        eligible: list[BatchItem] = []
        seen: set[RequestId] = set()

        def add_eligible(request_id: RequestId) -> None:
            if request_id in seen:
                return
            item = self._eligible_item(request_id)
            if item is not None:
                eligible.append(item)
                seen.add(request_id)

        for request_id, fairness in self._fairness.items():
            if fairness.batch_bypasses >= cfg.max_batch_bypasses:
                add_eligible(request_id)
        for request_id in self.running:
            add_eligible(request_id)

        room = None if cfg.max_running_requests is None else cfg.max_running_requests - len(self.running)
        boosted_waiting = [
            entry for entry in self.waiting if entry.admission_bypasses >= cfg.max_admission_bypasses
        ]
        ordered_waiting = boosted_waiting + [
            entry for entry in self.waiting if entry.admission_bypasses < cfg.max_admission_bypasses
        ]
        blocked_waiting: list[_WaitingEntry] = []
        for entry in ordered_waiting:
            if room is not None and room <= 0:
                blocked_waiting.append(entry)
                continue
            self._admit(entry)
            if room is not None:
                room -= 1
            add_eligible(entry.request.request_id)
        return eligible, blocked_waiting

    def _build_batch(self, eligible: list[BatchItem], events: list[Event]) -> ReadyBatch | None:
        """Accumulate budget-feasible work, then prepare it, shrinking on pressure.

        Candidates whose input tokens do not fit the remaining batch budget are
        skipped so smaller work can use the spare capacity. A prepared batch
        that fails KV capacity drops its lowest-priority item and retries. A
        single item that fails preparation is unrunnable only when its
        requirement exceeds the whole pool (the static check normally filters
        those first); failing current free capacity alone is temporary pressure
        and only defers the request.
        """
        cfg = self.config
        start = 0
        while start < len(eligible):
            trial: list[tuple[int, BatchItem]] = []
            used = 0
            scan = start
            while scan < len(eligible) and len(trial) < cfg.max_batch_seqs:
                cost = len(eligible[scan].input_ids)
                if used + cost <= cfg.max_batch_tokens:
                    trial.append((scan, eligible[scan]))
                    used += cost
                scan += 1
            if not trial:
                break  # remaining candidates cannot fit the budget this iteration
            while trial:
                items = tuple(item for _, item in trial)
                layout = self.kv.prepare_batch(items)
                if layout is not None:
                    return ReadyBatch(items=items, kv_layout=layout)
                dropped_at, dropped = trial.pop()
                if not trial:
                    state = self.running[dropped.request_id]
                    need = self.kv.estimate_additional_blocks(state.cache_handle, dropped)
                    if need > self.kv.total_blocks:
                        self._release_running(dropped.request_id)
                        events.append(FinishedEvent(request_id=dropped.request_id, reason="unrunnable"))
                    break
                # else: combination pressure; the dropped item is deferred
            start = dropped_at + 1
        return None

    def _recover_kv_capacity(self, eligible: list[BatchItem], events: list[Event]) -> ReadyBatch | None:
        """Free KV for the oldest eligible request and protect it until it finishes."""
        survivor = min(
            (item for item in eligible if item.request_id in self.running),
            key=lambda item: self._fairness[item.request_id].arrival,
            default=None,
        )
        if survivor is None:
            return None
        victims = sorted(
            (rid for rid in self.running if rid != survivor.request_id),
            key=lambda rid: self._fairness[rid].arrival,
            reverse=True,
        )
        for request_id in victims:
            state = self.running[request_id]
            entry = _WaitingEntry(
                request=state.request,
                arrival=self._fairness[request_id].arrival,
                generated_token_ids=state.generated_token_ids,
            )
            self._release_running(request_id)
            self.waiting.append(entry)
            self.waiting.sort(key=lambda entry: entry.arrival)
            self._protected_request_id = survivor.request_id
            batch = self._build_batch([survivor], events)
            if batch is not None or survivor.request_id not in self.running:
                return batch
        return None

    def _accrue_bypasses(
        self,
        batch: ReadyBatch | None,
        eligible: list[BatchItem],
        blocked_waiting: list[_WaitingEntry],
    ) -> None:
        """Count one bypass per eligible request omitted from the final batch."""
        selected = {item.request_id for item in batch.items} if batch is not None else set()
        for item in eligible:
            if item.request_id not in selected:
                fairness = self._fairness.get(item.request_id)
                if fairness is None:
                    continue  # terminated during this schedule() call, e.g. as unrunnable
                fairness.batch_bypasses = min(fairness.batch_bypasses + 1, self.config.max_batch_bypasses)
        for entry in blocked_waiting:
            entry.admission_bypasses = min(
                entry.admission_bypasses + 1, self.config.max_admission_bypasses
            )

    # ------------------------------------------------------------------
    # Request state helpers
    # ------------------------------------------------------------------

    def _admit(self, entry: _WaitingEntry) -> None:
        request = entry.request
        generated = entry.generated_token_ids
        # Rebuild only committed history. The last sample is still pending decode.
        replay = request.prompt_token_ids + tuple(generated[:-1]) if generated else ()
        acquired = self.kv.open(replay or request.prompt_token_ids)
        replay_complete = bool(replay) and acquired.matched_tokens == len(replay)
        self.waiting.remove(entry)
        self.running[request.request_id] = RunningRequest(
            request=request,
            phase="decode" if replay_complete else "prefill",
            # tokens already resident in the prefix cache skip (re)prefill
            prefill_cursor=acquired.matched_tokens,
            generated_token_count=len(generated),
            pending_decode_token_id=generated[-1] if generated else None,
            cache_handle=acquired.handle,
            generated_token_ids=generated,
            replay_input_ids=() if replay_complete else replay,
        )
        self._fairness[request.request_id] = _Fairness(arrival=entry.arrival)

    def _release_running(self, request_id: RequestId) -> None:
        state = self.running[request_id]
        self.kv.release(state.cache_handle)
        del self.running[request_id]
        del self._fairness[request_id]
        if request_id == self._protected_request_id:
            self._protected_request_id = None

    def _eligible_item(self, request_id: RequestId) -> BatchItem | None:
        state = self.running.get(request_id)
        if state is None or state.cancel_requested:
            return None
        return self._next_item(state)

    def _next_item(self, state: RunningRequest) -> BatchItem | None:
        """Build the next batch item for a running request, or ``None``."""
        request = state.request
        if state.phase == "prefill":
            prefill_tokens = state.replay_input_ids or request.prompt_token_ids
            if state.prefill_cursor >= len(prefill_tokens):
                return None
            stop = state.prefill_cursor + self.config.max_prefill_chunk_tokens
            chunk = prefill_tokens[state.prefill_cursor : stop]
            sample_next_token = not state.replay_input_ids and stop >= len(prefill_tokens)
            return BatchItem(
                request_id=request.request_id,
                phase="prefill",
                input_ids=chunk,
                context_length_before=state.prefill_cursor,
                cache_handle=state.cache_handle,
                sample_next_token=sample_next_token,
                sampling=request.sampling,
            )
        if state.pending_decode_token_id is None:
            return None
        # Committed history is the prompt plus generated tokens before the
        # pending one; generated_token_count includes the pending token.
        context_length_before = len(request.prompt_token_ids) + state.generated_token_count - 1
        return BatchItem(
            request_id=request.request_id,
            phase="decode",
            input_ids=(state.pending_decode_token_id,),
            context_length_before=context_length_before,
            cache_handle=state.cache_handle,
            sample_next_token=True,
            sampling=request.sampling,
        )

    def _reap_cancelled(self) -> list[Event]:
        events: list[Event] = []
        for request_id in [rid for rid, state in self.running.items() if state.cancel_requested]:
            self._release_running(request_id)
            events.append(FinishedEvent(request_id=request_id, reason="cancelled"))
        return events

    def _drop_unrunnable(self) -> list[Event]:
        """Remove running requests whose next operation cannot fit the pool."""
        events: list[Event] = []
        for request_id, state in list(self.running.items()):
            item = self._next_item(state)
            if item is None:
                continue
            if self.kv.estimate_additional_blocks(state.cache_handle, item) > self.kv.total_blocks:
                self._release_running(request_id)
                events.append(FinishedEvent(request_id=request_id, reason="unrunnable"))
        return events

    def _finish_reason(self, state: RunningRequest, sampled: int) -> FinishReason | None:
        if sampled in state.request.stop_token_ids:
            return "stop_token"
        if state.generated_token_count >= state.request.max_new_tokens:
            return "length"
        return None

    def _require_in_flight(self, batch: ReadyBatch) -> None:
        if self._in_flight is None or batch is not self._in_flight:
            raise RuntimeError("batch does not match the in-flight batch")

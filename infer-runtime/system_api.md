# Inference serving system API design draft

Status: proposed v1 contract for [the inference serving
runtime](https://github.com/kunxian-xia/llm-learning-journey/issues/47) and
[scheduler](https://github.com/kunxian-xia/llm-learning-journey/issues/56). This document specifies interfaces; it does
not implement them.

## Table of contents

- [Terminology](#terminology)
- [Scope and invariants](#scope-and-invariants)
- [Shared types](#shared-types)
- [Scheduler API](#scheduler-api)
  - [`add_request`](#scheduler-add-request)
  - [`cancel`](#scheduler-cancel)
  - [`schedule`](#scheduler-schedule)
  - [`complete`](#scheduler-complete)
  - [`fail`](#scheduler-fail)
- [KV cache manager API](#kv-cache-manager-api-used-by-the-scheduler)
  - [`open`](#kv-open)
  - [`total_blocks` and `block_size`](#kv-pool-geometry)
  - [`estimate_additional_blocks`](#kv-estimate-additional-blocks)
  - [`prepare_batch`](#kv-prepare-batch)
  - [`commit_batch`](#kv-commit-batch)
  - [`abort_batch`](#kv-abort-batch)
  - [`release`](#kv-release)
- [Model runner API](#model-runner-api-used-by-the-scheduler)
- [One-iteration lifecycle](#one-iteration-lifecycle)
- [Service-facing asynchronous API](#service-facing-asynchronous-api)

## Terminology

The serving stack has three nested units of work. A generation request advances one step at a time, and a model call
continuously batches ready steps from multiple generation requests.

- **Generation request**: the unit the current API exposes. One `TokenizedRequest` from admission to its
  `FinishedEvent`: prefill the prompt, then decode until a stop token or until `max_new_tokens` is reached. The
  output limit and the stop check bind per generation request.
- **Step**: one unit of progress for a generation request. A prefill step consumes a chunk of remaining prompt
  tokens; a decode step consumes exactly one previously sampled token and samples the next. A generation request in
  the decode phase decodes exactly one token per step.
- **Model call** (one iteration): one batched forward pass. A fresh batch is assembled from whatever steps are ready
  across all generation requests, and requests join and leave between calls (continuous batching). One model call
  advances multiple generation requests at once; `max_batch_tokens` and `max_batch_seqs` bind per model call.

```text
generation request r1 (prompt 12, 3 new tokens)    generation request r2 (prompt 4, 4 new tokens)

r1 steps:   prefill(0-4)  prefill(4-8)  prefill(8-12)  [d0]  [d1]  [d2]
r2 steps:                 prefill(prompt)              [f0]  [f1]  [f2]  [f3]

model calls continuously batch whatever steps are ready:

   model call 1   r1:prefill(0-4)
   model call 2   r1:prefill(4-8)     r2:prefill(prompt)
   model call 3   r1:prefill(8-12)    r2:decode(f0)
   model call 4   r1:decode(d0)       r2:decode(f1)
   model call 5   r1:decode(d1)       r2:decode(f2)
   model call 6   r1:decode(d2) → finish   r2:decode(f3) → finish
   ...
```

## Scope and invariants

The scheduler owns a waiting queue and a running pool. Each running request is in exactly one phase: `PREFILL` or
`DECODE`. There is one model batch in flight at a time. The scheduler can preempt requests between batches to
reclaim KV capacity.

The scheduler selects candidate work from waiting and running requests before asking the KV manager to prepare it.
The manager confirms and allocates slots for the selected batch's KV writes. It does not reserve the request's entire
possible generation when the request enters the running pool. A request may remain active between batches while its
future KV writes are not yet allocated.

The KV block pool is sized after model weights and a worst-case execution workspace for the configured batch limits have
been accounted for. The runner and scheduler must validate those limits together at initialization; otherwise token and
sequence limits alone cannot guarantee that a forward pass fits GPU memory. A reservation is an accounting claim on the
KV pool; physical blocks may be assigned as the request progresses. The manager must count allocated blocks,
outstanding reservation claims, and unpinned cached blocks so that the pool cannot be overcommitted.

## Shared types

The following signatures are illustrative Python types. `SamplingConfig` describes the sampling policy and `RequestId`
is a unique string.

```python
RequestId = str
Phase = Literal["prefill", "decode"]
FinishReason = Literal["stop_token", "length", "cancelled", "unrunnable", "error"]

@dataclass(frozen=True)
class SamplingConfig:
    """Sampling policy applied by the runner wherever `sample_next_token` is set."""

    temperature: float = 1.0  # 0.0 denotes greedy decoding
    top_k: int = 0  # keep the k highest-probability tokens; 0 disables
    top_p: float = 1.0  # nucleus: smallest set with cumulative probability >= top_p; 1.0 disables
    seed: int = 0  # seeds the per-request sampling RNG for reproducibility

@dataclass(frozen=True)
class TokenizedRequest:
    request_id: RequestId
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: frozenset[int]
    sampling: SamplingConfig

@dataclass
class RunningRequest:
    request: TokenizedRequest
    phase: Phase
    prefill_cursor: int
    generated_token_count: int
    pending_decode_token_id: int | None
    cache_handle: CacheHandle
    cancel_requested: bool = False

@dataclass(frozen=True)
class SchedulerConfig:
    max_batch_tokens: int
    max_batch_seqs: int
    max_prefill_chunk_tokens: int
    max_context_length: int
    max_running_requests: int | None = None
    max_admission_bypasses: int = 8
    max_batch_bypasses: int = 8

@dataclass(frozen=True)
class BatchItem:
    request_id: RequestId
    phase: Phase
    input_ids: tuple[int, ...]
    context_length_before: int
    cache_handle: CacheHandle
    sample_next_token: bool

@dataclass(frozen=True)
class ReadyBatch:
    items: tuple[BatchItem, ...]
    kv_layout: KVBatchLayout

@dataclass(frozen=True)
class ScheduleResult:
    batch: ReadyBatch | None
    events: tuple[Event, ...]

@dataclass(frozen=True)
class ItemOutput:
    request_id: RequestId
    sampled_token_id: int | None

@dataclass(frozen=True)
class RunnerOutput:
    items: tuple[ItemOutput, ...]

@dataclass(frozen=True)
class TokenEvent:
    request_id: RequestId
    token_id: int

@dataclass(frozen=True)
class FinishedEvent:
    request_id: RequestId
    reason: FinishReason

Event = TokenEvent | FinishedEvent

@dataclass(frozen=True)
class CachedPrefix:
    """A cache handle minted by `open`, plus the resident prefix it already covers."""

    handle: CacheHandle
    matched_tokens: int
```

A prefill item consumes a nonempty chunk of remaining prompt tokens. Only the final prefill chunk has
`sample_next_token=True`; earlier chunks return no token. A decode item consumes exactly one previously sampled token
that is not yet in KV and has `sample_next_token=True`. After a successful final prefill or decode step, the sampled
token is streamed and held as the next decode input if generation continues. A terminal sampled token need not be
written to KV. Sampling truncation (top-k, top-p) and temperature shaping run inside the runner before the sampled
token id is returned; the scheduler sees only the final id. The service layer owns text decoding; the scheduler emits
token IDs and does not decode individual tokens into text.

`KVBatchLayout` is an opaque runner-facing description of block tables, physical write slots, and lengths or positions.
The manager owns its physical representation. `RunnerOutput.items` contains exactly one result for each
`ReadyBatch.items` entry, matched by request ID. A partial prefill returns `sampled_token_id=None`; a final prefill
chunk or decode returns a token ID.

## Scheduler API

```python
class Scheduler:
    def add_request(self, request: TokenizedRequest) -> None: ...
    def cancel(self, request_id: RequestId) -> list[Event]: ...
    def schedule(self) -> ScheduleResult: ...
    def complete(self, batch: ReadyBatch, output: RunnerOutput) -> list[Event]: ...
    def fail(self, batch: ReadyBatch, error: Exception) -> list[Event]: ...
```

The running pool is scheduler-owned mutable state, keyed by request ID:

```python
running: dict[RequestId, RunningRequest]
```

`TokenizedRequest` remains immutable. `RunningRequest.phase` tracks the current phase, `prefill_cursor` is the number of
prompt tokens already committed to KV, and `generated_token_count` counts sampled output tokens, including a pending
token. `pending_decode_token_id` is the sampled token to consume on the next decode step; it is `None` before the first
sample or after termination. `cache_handle` owns the request's reservation and blocks. `cancel_requested` defers
cancellation until an in-flight model call no longer uses the request. `BatchItem` is a per-call snapshot derived from
this state, not an entry in the running pool.

<a id="scheduler-add-request"></a>
### `add_request(request) -> None`

Accepts an already tokenized request from the service layer and appends it to the waiting queue. It rejects duplicate
IDs, empty prompts, invalid output limits, requests exceeding model context (`max_context_length`), and requests whose
maximum KV requirement, computed with the manager's `block_size`, exceeds `total_blocks`. It does not reserve memory
or move the request into the running pool.

<a id="scheduler-cancel"></a>
### `cancel(request_id) -> list[Event]`

Removes a waiting request immediately, or marks a running request for cancellation and releases its KV resources as soon
as no model call uses them. If the request is in the current batch, cancellation takes effect after that batch returns.
The method returns any `FinishedEvent(reason="cancelled")` ready now; an in-flight request's event is returned by
`complete` or `fail`. Unknown IDs are an error.

<a id="scheduler-schedule"></a>
### `schedule() -> ScheduleResult`

Considers candidate work from both the waiting queue and running pool, applying the admission and batch fairness
policies. Waiting requests selected for a candidate batch enter the running pool with `phase=PREFILL` and a cache
handle opened via `open`, seeded with any resident prefix blocks; this is a request state, not a separate prefill
pool. A request skipped because capacity or batch limits prevent its selection
accrues the corresponding bypass count. Once it reaches the configured bound, the scheduler must prioritize it when
it can be admitted and its next operation can fit. This bounds scheduling opportunities, not wall-clock time.

The scheduler selects candidate prefill chunks and decode steps within `SchedulerConfig`; these limits must have been
validated against the runner's worst-case execution workspace at initialization. It then asks the KV manager to
prepare the selected candidate batch. If preparation returns `None`, it may reduce or change the candidate batch and
try again. It must not treat a failed combined batch preparation as proof that each included request is unrunnable.

If a request cannot fit in a batch with other work, the scheduler may defer it. If the request cannot make progress
even as the only item under the configured limits, it is individually unrunnable. `schedule` removes that request from
the active set, releases its cache handle, and includes `FinishedEvent(reason="unrunnable")` in `ScheduleResult.events`.
This check is made against the next required operation, so a request can become unrunnable during decoding. The
scheduler may continue planning other requests in the same call.

If runnable work remains, `schedule` calls `prepare_batch` and returns the fully executable batch in
`ScheduleResult.batch`. If no work can run, `batch` is `None`; `events` may still contain terminal events. Both fields
may be populated in one result. Calling `schedule` while a previous batch is in flight is an error.

The batch selection policy is internal to `schedule`. It must cap a single request's prefill chunk and use spare batch
capacity for other fitting work. Each running request that is eligible for work but omitted from a batch accrues one
batch bypass. Once it reaches `max_batch_bypasses`, the scheduler must prioritize it in the next batch where its next
operation can fit. This bounds scheduling opportunities, not wall-clock time. The scheduler must distinguish this
temporary batch pressure from an operation that cannot fit even by itself; only the latter is unrunnable. A one-token
decode can still be expensive when it reads a long KV history, so selection may use `context_length_before` as a cost
estimate in addition to input-token count.

When KV pressure blocks all eligible work, the scheduler can release other requests' cache handles so the oldest
eligible request can finish. It pauses new admissions during this recovery. Preempted requests return to the waiting
queue with their generated tokens intact. On readmission, they rebuild their committed KV history by replaying tokens
without sampling or emitting them again, then resume decoding from the last sampled token.

<a id="scheduler-complete"></a>
### `complete(batch, output) -> list[Event]`

Verifies that output corresponds to the in-flight batch, commits its KV writes, advances each request's prefill cursor
or decode progress, and changes a request from `PREFILL` to `DECODE` after its final prompt chunk. It checks stop-token
and `max_new_tokens` limits, queues `TokenEvent` objects for sampled non-stop tokens, and releases every finished
request's blocks and reservation before returning its `FinishedEvent`. Partial prefills produce no token event. The
returned events are handed to the service layer for streaming.

<a id="scheduler-fail"></a>
### `fail(batch, error) -> list[Event]`

Handles an exception from the model runner. It aborts uncommitted KV allocations, terminates the affected requests with
`reason="error"`, releases their resources, and returns their completion events. This is an exceptional recovery path,
not normal preemption.

## KV cache manager API used by the scheduler

```python
class KVCacheManager:
    total_blocks: int
    block_size: int

    def open(self, token_ids: tuple[int, ...]) -> CachedPrefix: ...
    def estimate_additional_blocks(self, handle: CacheHandle, item: BatchItem) -> int: ...
    def prepare_batch(self, items: tuple[BatchItem, ...]) -> KVBatchLayout | None: ...
    def commit_batch(self, layout: KVBatchLayout) -> None: ...
    def abort_batch(self, layout: KVBatchLayout) -> None: ...
    def release(self, handle: CacheHandle) -> None: ...
```

<a id="kv-open"></a>
### `open(token_ids) -> CachedPrefix`

Mints a cache handle for a new generation request and, in the same atomic step, pins the resident cached blocks that
cover a block-aligned prefix of `token_ids`. The returned `matched_tokens` tells the scheduler where the prompt
already resides: prefill items for the request start at that boundary, and a miss yields `matched_tokens` 0 with an
empty handle. Pinned blocks are refcounted for the handle and cannot be evicted or freed while it holds them; the
handle starts with no capacity of its own, and `prepare_batch` allocates slots for the uncovered tokens as usual.
Because the call takes ownership and distorts cache pressure, the scheduler calls it exactly once per request, at
admission — it is not an advisory lookup.

The contract mints a fresh handle per generation request today. A session-level extension — one handle retained
across a conversation's turns — would make every later turn a large `matched_tokens` hit, which is the shape
`open` is designed to support.

<a id="kv-pool-geometry"></a>
### `total_blocks` and `block_size`

Read-only pool geometry: `total_blocks` is the physical capacity of the KV block pool and `block_size` is the number
of token slots per block. The scheduler uses them at `add_request` to reject requests whose maximum KV requirement
exceeds the pool, and alongside `estimate_additional_blocks` to detect items that cannot fit the pool even when
considered alone.

<a id="kv-estimate-reservation"></a>
<a id="kv-estimate-additional-blocks"></a>
### `estimate_additional_blocks(handle, item) -> int`

Returns the number of additional KV blocks needed to prepare this item's writes for the given cache handle. The
estimate includes block rounding and copy-on-write requirements, and is measured in physical KV blocks. The scheduler
uses it to detect an item that cannot fit even when considered alone: if its requirement exceeds the manager's total
pool capacity, the item is unrunnable. A requirement that fits the total pool but exceeds current free capacity is
temporary pressure and must not by itself terminate the request. This estimate is advisory; `prepare_batch` remains
the atomic allocation check.

<a id="kv-prepare-batch"></a>
### `prepare_batch(items) -> KVBatchLayout | None`

After the scheduler selects candidate work, atomically allocates the physical slots needed for all KV writes in that
batch and returns the corresponding block tables, write-slot mappings, and context metadata. Returns `None` if the
selected batch cannot be prepared with currently available KV capacity; no partial allocation is retained. The
scheduler may then choose a smaller candidate batch. If even one request's next operation cannot be prepared alone,
the scheduler marks that request `unrunnable`; capacity pressure caused by combining requests is temporary and must not
terminate them. A single-item failure caused only by currently free capacity below the item's requirement is the same
temporary pressure: the scheduler defers the request rather than terminating it, because `unrunnable` is reserved for
requirements that cannot fit the pool itself. The manager's decision confirms KV capacity only; the scheduler remains
responsible for batch token, sequence, and runner-workspace limits.

<a id="kv-commit-batch"></a>
### `commit_batch(layout) -> None`

Marks a successfully executed batch's KV writes and sequence lengths as committed. Only a committed batch can supply
history to a later batch.

<a id="kv-abort-batch"></a>
### `abort_batch(layout) -> None`

Discards that batch's uncommitted allocations after runner failure and restores the last committed logical KV state.
Slots written during a failed run must not be exposed as valid history.

<a id="kv-release"></a>
### `release(handle) -> None`

Releases the handle's blocks back to the manager. Blocks not referenced by any other handle remain in the manager's
cache, keyed by their token content, as candidates for future `open` hits until the manager evicts them under its
own policy; blocks still referenced by other handles survive unchanged. The scheduler calls `release` on completion,
cancellation, or failure.

## Model runner API used by the scheduler

```python
class ModelRunner:
    def run(self, batch: ReadyBatch) -> RunnerOutput: ...
```

`run` receives a mixed batch whose KV writes already have physical slots. It builds flat, variable-length input tensors,
executes the forward pass with paged attention, writes the new KVs to the supplied slots, and samples where
`sample_next_token=True`. It returns one `ItemOutput` for every `BatchItem`. It does not alter scheduler queues, decide
admission, or release a request's KV resources.

## One-iteration lifecycle

```python
scheduler.add_request(tokenized_request)  # service layer, once per request

result = scheduler.schedule()
service.publish(result.events)
if result.batch is not None:
    try:
        output = model_runner.run(result.batch)
    except Exception as error:
        events = scheduler.fail(result.batch, error)
    else:
        events = scheduler.complete(result.batch, output)
    service.publish(events)
```

`complete` releases finished requests before `service.publish` runs. The next `schedule` call can therefore admit
waiting requests using the newly freed KV capacity.

## Service-facing asynchronous API

The service-facing mental model is a long-lived scheduler that accepts requests, owns the scheduling loop, and
delivers token and finish events back to the service. The service does not call `schedule`, `complete`, or `fail`
directly. Those operations remain internal scheduler steps. This section describes the intended boundary; exact
transport and shutdown semantics remain open design choices.

```python
class Scheduler:
    async def submit(self, request: TokenizedRequest) -> RequestStream: ...
    async def cancel(self, request_id: RequestId) -> None: ...
    async def run(self) -> None: ...

class ModelRunner:
    async def run(self, batch: ReadyBatch) -> RunnerOutput: ...

async def serve_request(scheduler: Scheduler, request: TokenizedRequest) -> None:
    events = await scheduler.submit(request)
    async for event in events:
        await service.publish(event)
```

`submit` makes the request available to the scheduler and returns a per-request stream. The scheduler's run loop admits
waiting requests, creates batches, awaits the model runner, commits or aborts KV work, and publishes resulting events
to the matching streams. A stream yields `TokenEvent`s in that request's token order and ends with exactly one
`FinishedEvent`. A scheduler failure or shutdown must also terminate open streams with a defined outcome.

Cancellation must be safe while the scheduler is planning or awaiting the runner. A request in an in-flight batch is
marked for cancellation and cleaned up after the runner returns; its stream then receives one cancellation finish
event. The implementation must define whether the runner call is awaited serially or can overlap with other work;
the current invariant remains one model batch in flight at a time.

This public async API is separate from the internal scheduling functions shown above. The current draft still needs to
reconcile their signatures and define `RequestStream`, stream backpressure, duplicate IDs, scheduler startup and
shutdown, and errors delivered after submission.

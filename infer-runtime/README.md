# Infer runtime

A standalone toy project for experimenting with an inference serving runtime.

## Batched paged runner

`make_qwen25_runner` implements the [`ModelRunner` contract](system_api.md#model-runner-api-used-by-the-scheduler)
for mixed prefill and decode batches. A batch can contain a single request. The model owns its entire forward pass, and the runner
core only builds the batch view, samples, and packages output. Layer order, MoE routing, rotary
math, and the language-model head live in the model; paged KV reads and writes live behind an
`AttentionBackend`. This keeps model structure out of the runner, so MoE and fused paged-attention
kernels land without touching the runner core.

```python
from infer_runtime.runner import make_qwen25_runner

# model is a loaded Transformers Qwen2ForCausalLM.
runner = make_qwen25_runner(model, num_blocks=140, block_size=16)
output = runner.run(batch)  # a ReadyBatch whose kv_layout came from runner.manager.prepare_batch
```

The seams are `Model.forward(view, attention, placement) -> ForwardResult`, the
`AttentionBackend` (`write_kv` / `attend`, today the gather+SDPA `ReferenceSDPA`, later a fused
paged-attention kernel), and `Placement` (tensor/expert-parallel geometry whose `tp_size=1`
default makes every collective a no-op, so multi-GPU variants stay model-internal).

`Qwen25TPModel` adds the tensor-parallel variant on the same seams: shards are built
non-destructively from a CPU-resident checkpoint (`build_tp_shard` — each rank transfers only its
slice to the device), attention runs on each rank's head slice, two `all_reduce` points combine
partial sums per layer, and logits are vocab-sharded. It is tested on one GPU with `MiniTPGroup`:
two simulated ranks run in threads sharing a process, blocking collectives stand in for NCCL, and
both ranks must sample exactly what the single-GPU runner samples.

Correctness tests build batches by hand (shared system prompts with different user tokens, chunked
prefills, prefill and decode mixed in one batch) and compare every item against a Hugging Face full
forward of that item's sequence, alone and batched.

Install the `test` extra and run `pytest` from this directory. The text-to-text integration test uses a cached
Qwen2.5-0.5B-Instruct checkpoint.

## Async request API

Use `AsyncScheduler` to submit tokenized requests and stream their token and finish events in an asyncio service.
Start its scheduling loop once and share the instance across requests.

```python
import asyncio

from infer_runtime import AsyncScheduler, Scheduler

async def serve_requests(config, runner, requests, publish):
    scheduler = AsyncScheduler(Scheduler(config, runner.manager), runner)
    worker = asyncio.create_task(scheduler.run())

    async def stream_request(request):
        events = await scheduler.submit(request)
        async for event in events:
            await publish(event)

    try:
        await asyncio.gather(*(stream_request(request) for request in requests))
    finally:
        await scheduler.aclose()
        await worker
```

## Benchmark CI

The [inference benchmark workflow](../.github/workflows/inference-benchmark.yml) runs
[`benchmarks/benchmark_7b.py`](benchmarks/benchmark_7b.py) on one self-hosted CUDA GPU with the pinned pretrained
`Qwen/Qwen2.5-7B` checkpoint loaded in FP16. The first run downloads the weights to
`/home/runner/_work/_hf_cache` on the runner's persistent work volume. Later runs load the same revision from disk.

The script times one all-prefill batch of eight synthetic 512-token prompts and 32 all-decode steps. The workflow
publishes model initialization time, KV pool size, prefill latency, and decode latency and throughput in the job summary,
a JSON artifact, and a same-repository PR comment. Results are report-only.

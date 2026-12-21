# Infer runtime

A standalone toy project for experimenting with an inference serving runtime.

Start with the [single-request API contract](API.md) for issue #49.

## Qwen2.5 prefill and decode adapter

`Qwen25Decoder` takes an already-loaded Hugging Face `Qwen2ForCausalLM` for its weights and non-attention layers. It computes causal attention and maintains its own per-layer KV cache without calling the Hugging Face transformer forward method. `prefill(input_ids)` starts a cache; `prefill(input_ids, kv_cache)` appends a batch of input tokens to it; `decode_step(new_token, kv_cache)` consumes one generated token. All return last-position next-token logits, and existing caches advance in place. Qwen2.5 text checkpoints use this model architecture. This first version handles one sequence on one device and full-attention configurations.

```python
from transformers import AutoModelForCausalLM
from infer_runtime.adapters import Qwen25Decoder

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
decoder = Qwen25Decoder(model)
cache, logits = decoder.prefill([1, 2, 3])  # use IDs from the matching tokenizer
logits = decoder.decode_step(4, cache)
```

Install the project with its `test` extra and run `pytest` from this directory. The correctness tests initialize a tiny Qwen2 model locally and compare cached logits against uncached Hugging Face forward passes; they do not download checkpoint weights.

## Batched paged runner

`make_qwen25_runner` implements the `ModelRunner` contract from `system_api.md` for mixed prefill
and decode batches. The model owns its entire forward pass, and the runner
core only builds the batch view, samples, and packages output. Layer order, MoE routing, rotary
math, and the language-model head live in the model; paged KV reads and writes live behind an
`AttentionBackend`. This keeps model structure out of the runner, so MoE and fused paged-attention
kernels land without touching the runner core.

```python
from infer_runtime.runner import make_qwen25_runner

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

## Qwen3-Coder MoE adapter

`Qwen3CoderDecoder` accepts an already-loaded `Qwen3MoeForCausalLM` on one device, including the architecture of `Qwen/Qwen3-Coder-30B-A3B-Instruct`. It uses the model's Q/K normalization and routed expert MLPs while maintaining its own full-attention KV cache. It has the same `prefill(input_ids, kv_cache=None)` and `decode_step(new_token, kv_cache)` interface. Sliding-window configurations are rejected.

```python
from infer_runtime.adapters import Qwen3CoderDecoder

# model: Qwen3MoeForCausalLM, already loaded on one device
decoder = Qwen3CoderDecoder(model)
cache, logits = decoder.prefill([1, 2, 3])  # use IDs from the matching tokenizer
cache, logits = decoder.prefill([4, 5], cache)
```

Correctness tests use a small local Qwen3 MoE configuration and compare its logits with Hugging Face full forward passes; they do not download the 30B checkpoint.

To measure the real 4-bit checkpoint, install this package, `autoawq==0.2.9`, `accelerate`, and `transformers==4.52.3` in a separate Python environment with CUDA PyTorch, then run:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python benchmarks/compare_qwen3_coder_awq.py
```

The benchmark uses a pinned revision of `QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ` and runs both `Qwen3CoderDecoder` and Hugging Face cached forward on its actual weights. It reports prefill and decode latency, logit differences, and whether the top token matches. The AWQ MoE path can amplify small floating-point differences, so inspect those accuracy fields alongside throughput. AutoAWQ misinterprets the checkpoint's `.mlp.gate` exclusion as a layer-relative name, so the benchmark corrects that config entry in a temporary directory of symlinks; the checkpoint files remain untouched. This benchmark is separate from the Qwen2.5 CI regression gate.

## Benchmark CI

The [inference benchmark workflow](../.github/workflows/inference-benchmark.yml) runs
[`benchmarks/benchmark_7b.py`](benchmarks/benchmark_7b.py) on one self-hosted CUDA GPU with the pinned pretrained
`Qwen/Qwen2.5-7B` checkpoint loaded in FP16. The first run downloads the weights to
`/home/runner/_work/_hf_cache` on the runner's persistent work volume. Later runs load the same revision from disk.

The script times one all-prefill batch of eight synthetic 512-token prompts and 32 all-decode steps. The workflow
publishes model initialization time, KV pool size, prefill latency, and decode latency and throughput in the job summary,
a JSON artifact, and a same-repository PR comment. Results are report-only.

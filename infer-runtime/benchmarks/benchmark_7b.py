"""Qwen2.5-7B prefill and decode benchmark for the paged runner.

Loads a pinned pretrained checkpoint from Hugging Face. The Hub cache reuses
downloaded weights between runs. The benchmark uses synthetic prompt token IDs
and reports latency, throughput and KV pool size.

Run from the project directory on a CUDA machine:

    # Single GPU
    PYTHONPATH=src python benchmarks/benchmark_7b.py

    # Simulated TP=2 on a single GPU (threaded MiniTPGroup)
    PYTHONPATH=src python benchmarks/benchmark_7b.py --tp-size 2

    # Multi-GPU TP=2 via torchrun (NCCL)
    PYTHONPATH=src torchrun --nproc_per_node=2 benchmarks/benchmark_7b.py --tp-size 2

The full-vocabulary model needs about 15 GiB in float16; float32 (about 29 GiB)
does not fit on a 24 GiB card, so float16 is the default.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from infer_runtime.paged_kv import KVPoolGeometry, PagedKVCacheManager, allocate_kv_pool
from infer_runtime.runner import (
    MiniTPGroup,
    ModelRunner,
    Placement,
    Qwen25TPModel,
    ReferenceSDPA,
    TritonPagedAttention,
    build_tp_shard,
    make_qwen25_runner,
)
from infer_runtime.types import BatchItem, ReadyBatch, RunnerOutput, SamplingConfig
from transformers import AutoConfig, Qwen2Config, Qwen2ForCausalLM


DEFAULT_MODEL = "Qwen/Qwen2.5-7B"
DEFAULT_REVISION = "d149729398750b98c0af14eb82c78cfe92750796"


def make_attention(pool, backend: str):
    """Build the attention backend the benchmark was asked to measure."""
    if backend == "reference":
        return ReferenceSDPA(pool)
    if TritonPagedAttention is None:
        raise SystemExit("triton is not installed in this environment")
    return TritonPagedAttention(pool)


def make_tp_runner(
    sharded: Qwen2ForCausalLM,
    placement: Placement,
    num_blocks: int,
    block_size: int,
    attention_backend: str,
) -> ModelRunner:
    """Wire one TP rank: local-head KV pool, attention backend, placement."""
    geometry = KVPoolGeometry(
        num_layers=int(sharded.config.num_hidden_layers),
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=placement.shard(int(sharded.config.num_key_value_heads))[0],
        head_dim=int(sharded.model.layers[0].self_attn.head_dim),
    )
    parameter = next(sharded.parameters())
    manager = PagedKVCacheManager(allocate_kv_pool(geometry, parameter.device, parameter.dtype))
    runner = ModelRunner(Qwen25TPModel(sharded, placement), manager, placement)
    runner.attach(make_attention(manager.pool, attention_backend))
    return runner


def prefill_batch(
    runner: ModelRunner, sequences: list[list[int]], sampling: SamplingConfig
) -> tuple[list, RunnerOutput]:
    """One prefill item per sequence, all in one batch; commits after the run."""
    handles = [runner.manager.open(tuple(sequence)).handle for sequence in sequences]
    items = tuple(
        BatchItem(f"r{index}", "prefill", tuple(sequence), 0, handle, True, sampling)
        for index, (sequence, handle) in enumerate(zip(sequences, handles))
    )
    layout = runner.manager.prepare_batch(items)
    assert layout is not None, "prefill batch did not fit the KV pool"
    outputs = runner.run(ReadyBatch(items=items, kv_layout=layout))
    runner.manager.commit_batch(layout)
    return handles, outputs


def run_benchmark_steps(
    runner: ModelRunner,
    sequences: list[list[int]],
    sampling: SamplingConfig,
    prompt_length: int,
    decode_steps: int,
    device: torch.device,
    barrier: Callable[[], None] | None = None,
) -> tuple[float, float, RunnerOutput]:
    """Warm up, time prefill, and time decode steps for one runner."""
    warmup_handles, _ = prefill_batch(runner, sequences, sampling)
    for handle in warmup_handles:
        runner.manager.release(handle)
    torch.cuda.synchronize(device)
    if barrier is not None:
        barrier()

    start = time.perf_counter()
    handles, prefill_outputs = prefill_batch(runner, sequences, sampling)
    torch.cuda.synchronize(device)
    if barrier is not None:
        barrier()
    prefill_seconds = time.perf_counter() - start

    # Decode steps: every sequence consumes its last sampled token and reads its
    # full committed history. The first step consumes the prefill's sample.
    outputs = prefill_outputs
    start = time.perf_counter()
    for step in range(decode_steps):
        items = tuple(
            BatchItem(
                f"r{index}", "decode", (outputs.items[index].sampled_token_id,),
                prompt_length + step, handle, True, sampling,
            )
            for index, handle in enumerate(handles)
        )
        layout = runner.manager.prepare_batch(items)
        assert layout is not None, f"decode step {step} did not fit the KV pool"
        outputs = runner.run(ReadyBatch(items=items, kv_layout=layout))
        runner.manager.commit_batch(layout)
    torch.cuda.synchronize(device)
    if barrier is not None:
        barrier()
    decode_seconds = (time.perf_counter() - start) / decode_steps

    for handle in handles:
        runner.manager.release(handle)
    return prefill_seconds, decode_seconds, outputs


def _resolve_tp(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[int, str]:
    """Resolve effective (tp_size, tp_backend) from CLI args and torchrun env."""
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    tp_size = env_world if args.tp_size is None else args.tp_size
    if tp_size < 1:
        parser.error("--tp-size must be at least 1")

    if args.tp_backend == "auto":
        if env_world > 1:
            tp_backend = "nccl"
        elif tp_size > 1:
            tp_backend = "mini"
        else:
            tp_backend = "none"
    else:
        tp_backend = args.tp_backend

    if tp_size == 1:
        if args.tp_backend != "auto":
            parser.error("--tp-backend requires --tp-size > 1")
        return 1, "none"

    if tp_backend == "nccl":
        if env_world <= 1:
            parser.error("--tp-backend nccl requires launching with torchrun (WORLD_SIZE > 1)")
        if tp_size != env_world:
            parser.error(f"--tp-size ({tp_size}) must match WORLD_SIZE ({env_world}) under torchrun")
    elif tp_backend == "mini" and env_world > 1:
        parser.error("--tp-backend mini runs in a single process; do not launch under torchrun")

    return tp_size, tp_backend


def _validate_tp_divisibility(config: Qwen2Config, tp_size: int, parser: argparse.ArgumentParser) -> None:
    for name, dim in (
        ("num_attention_heads", int(config.num_attention_heads)),
        ("num_key_value_heads", int(config.num_key_value_heads)),
        ("intermediate_size", int(config.intermediate_size)),
        ("vocab_size", int(config.vocab_size)),
    ):
        if dim % tp_size != 0:
            parser.error(f"--tp-size {tp_size} does not divide {name} ({dim})")


def _make_sequences(vocab: int, batch_size: int, prompt_length: int, seed: int) -> list[list[int]]:
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randint(0, vocab, (prompt_length,), generator=generator).tolist()
        for _ in range(batch_size)
    ]


def _pool_bytes(runner: ModelRunner) -> int:
    pool = runner.manager.pool
    return pool.k.numel() * pool.k.element_size() * 2


def _report(
    args: argparse.Namespace,
    config: Qwen2Config,
    tp_size: int,
    tp_backend: str,
    init_seconds: float,
    pool_bytes_per_rank: int,
    prefill_seconds: float,
    decode_seconds: float,
    device: torch.device,
) -> None:
    pool_bytes = pool_bytes_per_rank * tp_size
    results = {
        "model": args.model,
        "revision": args.revision,
        "vocab_size": int(config.vocab_size),
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(device),
        "tp_size": tp_size,
        "tp_backend": tp_backend,
        "attention_backend": args.attention_backend,
        "batch_size": args.batch_size,
        "prompt_length": args.prompt_length,
        "decode_steps": args.decode_steps,
        "block_size": args.block_size,
        "init_seconds": round(init_seconds, 2),
        "kv_pool_bytes": pool_bytes,
        "kv_pool_bytes_per_rank": pool_bytes_per_rank,
        "prefill_ms": round(prefill_seconds * 1000, 2),
        "prefill_ms_per_1k_tokens": round(
            prefill_seconds * 1000 / (args.batch_size * args.prompt_length / 1000), 2
        ),
        "decode_ms_per_step": round(decode_seconds * 1000, 2),
        "decode_tokens_per_second": round(args.batch_size / decode_seconds, 2),
    }
    print(f"model init: {init_seconds:.2f} s; KV pool: {pool_bytes / 2**30:.2f} GiB "
          f"({pool_bytes_per_rank / 2**30:.2f} GiB/rank, tp={tp_size}, backend={tp_backend})")
    print(f"prefill: {results['prefill_ms']:.2f} ms "
          f"({results['prefill_ms_per_1k_tokens']} ms/1k tokens)")
    print(f"decode: {results['decode_ms_per_step']:.2f} ms/step "
          f"({results['decode_tokens_per_second']} tokens/s across the batch)")
    result_json = json.dumps(results, indent=2) + "\n"
    print(result_json, end="")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "result.json").write_text(result_json)
        report = [
            "<!-- inference-serving-benchmark -->",
            "### Qwen2.5 paged runner benchmark",
            "",
            f"{results['model']} · {results['gpu']} · {args.dtype} · TP {tp_size} ({tp_backend})",
            f"Attention backend: **{args.attention_backend}**. "
            f"{args.batch_size} requests × {args.prompt_length} prompt tokens, "
            f"{args.decode_steps} decode steps.",
            "",
            "| Metric | Result |",
            "| --- | ---: |",
            f"| Model initialization | {init_seconds:.2f} s |",
            f"| KV pool | {pool_bytes / 2**30:.2f} GiB |",
            f"| Prefill | {results['prefill_ms']:.2f} ms |",
            f"| Decode latency | {results['decode_ms_per_step']:.2f} ms/step |",
            f"| Aggregate decode throughput | {results['decode_tokens_per_second']:.2f} tokens/s |",
            "",
        ]
        (args.output_dir / "comment.md").write_text("\n".join(report))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local Qwen2 checkpoint.")
    parser.add_argument("--revision", help="Checkpoint revision. The default model uses a pinned commit.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prompt-length", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--kv-blocks", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--seed", type=int, default=2026, help="Seed for the synthetic prompt token IDs.")
    parser.add_argument("--output-dir", type=Path, help="Write the JSON results and a Markdown summary here.")
    parser.add_argument(
        "--tp-size", type=int, default=None,
        help="Tensor-parallel world size (defaults to WORLD_SIZE under torchrun, else 1).",
    )
    parser.add_argument(
        "--tp-backend", choices=["auto", "mini", "nccl"], default="auto",
        help="TP collective backend: 'mini' simulates ranks in threads on one GPU, "
             "'nccl' uses torch.distributed under torchrun.",
    )
    parser.add_argument(
        "--attention-backend", choices=["reference", "triton"], default="reference",
        help="Attention backend to measure: the SDPA reference or the fused Triton kernel.",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA GPU")
    if args.attention_backend == "triton" and TritonPagedAttention is None:
        parser.error("triton is not installed in this environment")
    if args.model == DEFAULT_MODEL and args.revision is None:
        args.revision = DEFAULT_REVISION

    tp_size, tp_backend = _resolve_tp(args, parser)
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    if not isinstance(config, Qwen2Config):
        parser.error("the benchmark requires a Qwen2 checkpoint")
    if tp_size > 1:
        _validate_tp_divisibility(config, tp_size, parser)

    dtype = getattr(torch, args.dtype)
    sampling = SamplingConfig(temperature=0.0)
    sequences = _make_sequences(int(config.vocab_size), args.batch_size, args.prompt_length, args.seed)

    def load_model() -> Qwen2ForCausalLM:
        return Qwen2ForCausalLM.from_pretrained(
            args.model, revision=args.revision, config=config, dtype=dtype,
        ).eval()

    if tp_size == 1:
        device = torch.device("cuda")
        init_start = time.perf_counter()
        model = load_model().to(device)
        runner = make_qwen25_runner(model, num_blocks=args.kv_blocks, block_size=args.block_size)
        runner.attach(make_attention(runner.manager.pool, args.attention_backend))
        init_seconds = time.perf_counter() - init_start
        prefill_seconds, decode_seconds, _ = run_benchmark_steps(
            runner, sequences, sampling, args.prompt_length, args.decode_steps, device
        )
        _report(
            args, config, tp_size, tp_backend, init_seconds, _pool_bytes(runner),
            prefill_seconds, decode_seconds, device,
        )
        return

    if tp_backend == "mini":
        device = torch.device("cuda")
        init_start = time.perf_counter()
        full_model = load_model()
        group = MiniTPGroup(tp_size)
        devices = (device,) * tp_size
        runners = []
        for rank in range(tp_size):
            sharded = build_tp_shard(full_model, rank, tp_size, device=device, dtype=dtype)
            placement = Placement(
                devices=devices, tp_size=tp_size, rank=rank, process_group=group
            )
            runners.append(make_tp_runner(
                sharded, placement, args.kv_blocks, args.block_size, args.attention_backend
            ))
        del full_model
        torch.cuda.synchronize(device)
        init_seconds = time.perf_counter() - init_start

        barrier = threading.Barrier(tp_size)

        def _sync() -> None:
            barrier.wait(timeout=60.0)

        def _run_rank(rank: int) -> tuple[float, float, RunnerOutput]:
            ok = False
            try:
                result = run_benchmark_steps(
                    runners[rank], sequences, sampling, args.prompt_length, args.decode_steps,
                    device, barrier=_sync,
                )
                ok = True
                return result
            finally:
                if not ok:
                    barrier.abort()

        with ThreadPoolExecutor(max_workers=tp_size) as pool:
            futures = [pool.submit(_run_rank, rank) for rank in range(tp_size)]
            rank_results = [future.result() for future in futures]

        prefill_seconds, decode_seconds, rank0_outputs = rank_results[0]
        for rank, (_, _, outputs) in enumerate(rank_results[1:], start=1):
            assert outputs == rank0_outputs, f"rank {rank} sampled differently from rank 0"

        _report(
            args, config, tp_size, tp_backend, init_seconds, _pool_bytes(runners[0]),
            prefill_seconds, decode_seconds, device,
        )
        return

    # tp_backend == "nccl" under torchrun
    dist.init_process_group(backend="nccl")
    try:
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)

        init_start = time.perf_counter()
        full_model = load_model()
        sharded = build_tp_shard(full_model, rank, tp_size, device=device, dtype=dtype)
        del full_model
        placement = Placement(
            devices=(device,) * tp_size, tp_size=tp_size, rank=rank, process_group=dist.group.WORLD
        )
        runner = make_tp_runner(sharded, placement, args.kv_blocks, args.block_size,
                                args.attention_backend)
        torch.cuda.synchronize(device)
        dist.barrier()
        init_seconds = time.perf_counter() - init_start

        prefill_seconds, decode_seconds, _ = run_benchmark_steps(
            runner, sequences, sampling, args.prompt_length, args.decode_steps,
            device, barrier=dist.barrier,
        )
        if rank == 0:
            _report(
                args, config, tp_size, tp_backend, init_seconds, _pool_bytes(runner),
                prefill_seconds, decode_seconds, device,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

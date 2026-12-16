"""Qwen2.5-7B mixed-batch benchmark for the paged runner.

Builds a model with Qwen2.5-7B's exact architecture — the full released
vocabulary included — but randomly initialized weights. This exercises the real
serving shapes (28 layers, GQA 28:4, head_dim 128, 152064 vocab) without
downloading a checkpoint. Random weights make output meaningless as language,
so the benchmark reports timing and memory, not generation quality; the
runner-test suite covers correctness at tiny scale.

Run from the project directory on a CUDA machine:

    PYTHONPATH=src python benchmarks/benchmark_7b.py

The full-vocabulary model needs about 15 GiB in float16; float32 (about 29 GiB)
does not fit on a 24 GiB card, so float16 is the default.
"""

import argparse
import json
import time

import torch
from infer_runtime.runner import make_qwen25_runner
from infer_runtime.types import BatchItem, ReadyBatch, SamplingConfig
from transformers import Qwen2Config, Qwen2ForCausalLM


def qwen25_7b_config(vocab_size: int = 152064) -> Qwen2Config:
    """Qwen2.5-7B's architecture (Qwen/Qwen2.5-7B config.json).

    Every dimension matches the released checkpoint: 28 layers, 28 attention
    heads over 4 key-value heads, head_dim 128 (implied 3584/28 in the released
    model, passed explicitly here), rope_theta 1e6, the full 152064 vocabulary.
    max_position_embeddings is capped at 4096 to bound the rotary tables; the
    released model uses 131072.
    """
    return Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=4096,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
    )


def prefill_batch(runner, sequences, sampling):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prompt-length", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--kv-blocks", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA GPU")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    init_start = time.perf_counter()
    model = Qwen2ForCausalLM(qwen25_7b_config()).eval().to(getattr(torch, args.dtype)).to(device)
    init_seconds = time.perf_counter() - init_start
    runner = make_qwen25_runner(model, num_blocks=args.kv_blocks, block_size=args.block_size)
    sampling = SamplingConfig(temperature=0.0)

    generator = torch.Generator().manual_seed(2026)
    vocab = model.config.vocab_size
    sequences = [
        torch.randint(0, vocab, (args.prompt_length,), generator=generator).tolist()
        for _ in range(args.batch_size)
    ]
    pool_bytes = runner.manager.pool.k.numel() * runner.manager.pool.k.element_size() * 2
    results = {
        "model": "Qwen2.5-7B architecture (random weights)",
        "vocab_size": vocab,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(),
        "batch_size": args.batch_size,
        "prompt_length": args.prompt_length,
        "decode_steps": args.decode_steps,
        "block_size": args.block_size,
        "init_seconds": round(init_seconds, 2),
        "kv_pool_bytes": pool_bytes,
    }
    print(f"model init: {init_seconds:.2f} s; KV pool: {pool_bytes / 2**30:.2f} GiB")

    # Warm up kernels and the allocator, then time a full prefill batch.
    warmup_handles, _ = prefill_batch(runner, sequences, sampling)
    for handle in warmup_handles:
        runner.manager.release(handle)
    torch.cuda.synchronize()
    start = time.perf_counter()
    handles, prefill_outputs = prefill_batch(runner, sequences, sampling)
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - start
    results["prefill_ms"] = round(prefill_seconds * 1000, 2)
    results["prefill_ms_per_1k_tokens"] = round(
        prefill_seconds * 1000 / (args.batch_size * args.prompt_length / 1000), 2
    )
    print(f"prefill: {prefill_seconds * 1000:.2f} ms "
          f"({results['prefill_ms_per_1k_tokens']} ms/1k tokens)")

    # Decode steps: every sequence consumes its last sampled token and reads its
    # full committed history. The first step consumes the prefill's sample.
    outputs = prefill_outputs
    start = time.perf_counter()
    for step in range(args.decode_steps):
        items = tuple(
            BatchItem(
                f"r{index}", "decode", (outputs.items[index].sampled_token_id,),
                args.prompt_length + step, handle, True, sampling,
            )
            for index, handle in enumerate(handles)
        )
        layout = runner.manager.prepare_batch(items)
        assert layout is not None, f"decode step {step} did not fit the KV pool"
        outputs = runner.run(ReadyBatch(items=items, kv_layout=layout))
        runner.manager.commit_batch(layout)
    torch.cuda.synchronize()
    decode_seconds = (time.perf_counter() - start) / args.decode_steps
    results["decode_ms_per_step"] = round(decode_seconds * 1000, 2)
    results["decode_tokens_per_second"] = round(args.batch_size / decode_seconds, 2)
    print(f"decode: {decode_seconds * 1000:.2f} ms/step "
          f"({results['decode_tokens_per_second']} tokens/s across the batch)")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

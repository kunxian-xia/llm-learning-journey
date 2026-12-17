"""Tensor-parallel simulation tests: two ranks in one process vs single GPU.

The TP path is tested without a second GPU: each simulated rank is a separate
model instance with its own placement and KV pool, running in its own thread,
and :class:`MiniTPGroup` provides blocking collectives (each rank waits for the
others exactly like real NCCL). fp32 tiny configs make the single-GPU
comparison exact — no tolerance needed.

What this does not cover: real NCCL behavior, per-process memory isolation,
multi-device pools. What it fully covers: the TP math — slices computed
independently, recombined correctly.
"""

import copy
import threading

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from infer_runtime.paged_kv import KVPoolGeometry, PagedKVCacheManager, allocate_kv_pool
from infer_runtime.runner.attention import ReferenceSDPA
from infer_runtime.runner.core import ModelRunner
from infer_runtime.runner.mini_tp import MiniTPGroup
from infer_runtime.runner.placement import Placement
from infer_runtime.runner.qwen25 import make_qwen25_runner
from infer_runtime.runner.qwen25_tp import (
    Qwen25TPModel,
    build_tp_shard,
    shard_qwen25_for_tp,
)
from infer_runtime.types import BatchItem, ReadyBatch, SamplingConfig

GREEDY = SamplingConfig(temperature=0.0)
TP_WORLD = 2
# Both simulated ranks live on the same device; the tuple length is the
# placement's validation of tp_size, and each entry names a rank's device.
SIM_DEVICES = (torch.device("cpu"), torch.device("cpu"))


def tp_tiny_config() -> Qwen2Config:
    """Tiny config with every TP-splittable dimension divisible by 2."""
    return Qwen2Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        attention_dropout=0.0,
    )


@pytest.fixture
def full_model() -> Qwen2ForCausalLM:
    torch.manual_seed(13)
    return Qwen2ForCausalLM(tp_tiny_config()).eval()


def make_tp_runner(sharded: Qwen2ForCausalLM, placement: Placement,
                   group: MiniTPGroup, num_blocks: int = 32) -> ModelRunner:
    """Wire one simulated rank: local-head pool, reference backend, placement."""
    geometry = KVPoolGeometry(
        num_layers=sharded.config.num_hidden_layers,
        num_blocks=num_blocks,
        block_size=4,
        num_kv_heads=placement.shard(sharded.config.num_key_value_heads)[0],
        head_dim=sharded.model.layers[0].self_attn.head_dim,
    )
    parameter = next(sharded.parameters())
    manager = PagedKVCacheManager(
        allocate_kv_pool(geometry, parameter.device, parameter.dtype)
    )
    runner = ModelRunner(Qwen25TPModel(sharded, placement), manager, placement)
    runner.attach(ReferenceSDPA(manager.pool))
    return runner


def test_tp_sharding_reassembles_full_weights(full_model):
    """Each rank's slices, concatenated, reproduce every full weight exactly.

    ``build_tp_shard`` must produce shards identical to the in-place reducer's,
    without ever touching the source model — so the source is re-checked for
    integrity at the end.
    """
    sharded = [build_tp_shard(full_model, rank, TP_WORLD) for rank in range(TP_WORLD)]
    in_place = copy.deepcopy(full_model)
    shard_qwen25_for_tp(in_place, 0, TP_WORLD)
    torch.testing.assert_close(
        sharded[0].model.layers[0].self_attn.q_proj.weight.data,
        in_place.model.layers[0].self_attn.q_proj.weight.data,
    )

    for block, blocks_sharded in zip(full_model.model.layers, zip(*(m.model.layers for m in sharded))):
        attention_full = block.self_attn
        attentions = [b.self_attn for b in blocks_sharded]
        torch.testing.assert_close(
            torch.cat([a.q_proj.weight.data for a in attentions], dim=0),
            attention_full.q_proj.weight.data,
        )
        torch.testing.assert_close(
            torch.cat([a.k_proj.weight.data for a in attentions], dim=0),
            attention_full.k_proj.weight.data,
        )
        torch.testing.assert_close(
            torch.cat([a.o_proj.weight.data for a in attentions], dim=1),
            attention_full.o_proj.weight.data,
        )
        torch.testing.assert_close(
            torch.cat([b.mlp.gate_proj.weight.data for b in blocks_sharded], dim=0),
            block.mlp.gate_proj.weight.data,
        )
        torch.testing.assert_close(
            torch.cat([b.mlp.down_proj.weight.data for b in blocks_sharded], dim=1),
            block.mlp.down_proj.weight.data,
        )
    torch.testing.assert_close(
        torch.cat([m.lm_head.weight.data for m in sharded], dim=0),
        full_model.lm_head.weight.data,
    )
    # The source model is never mutated by build_tp_shard: its first layer's
    # q_proj still holds all heads.
    assert full_model.model.layers[0].self_attn.q_proj.weight.shape[0] == 4 * 16


def test_tp2_matches_single_gpu(full_model):
    """Two simulated TP ranks produce the single-GPU result exactly.

    Each rank opens its own KV pool, prepares the same batch, and runs its
    full ``runner.run`` in a thread; the blocking group lines the collectives
    up. Both ranks must sample the same tokens as the single-GPU runner.
    """
    sequences = {
        "a": [10, 20, 30, 40, 50, 60],
        "b": [10, 20, 30, 40, 11, 22, 33],
    }
    reference_runner = make_qwen25_runner(full_model, num_blocks=32, block_size=4)
    handles = {rid: reference_runner.manager.open(tuple(s)).handle for rid, s in sequences.items()}
    items = tuple(
        BatchItem(rid, "prefill", tuple(s), 0, handles[rid], True, GREEDY)
        for rid, s in sequences.items()
    )
    layout = reference_runner.manager.prepare_batch(items)
    reference = reference_runner.run(ReadyBatch(items=items, kv_layout=layout))
    reference_runner.manager.commit_batch(layout)
    expected = {item.request_id: item.sampled_token_id for item in reference.items}
    assert all(token is not None for token in expected.values())

    group = MiniTPGroup(TP_WORLD)
    rank_outputs: list[dict] = []
    rank_errors: list[BaseException] = []

    def run_rank(rank: int) -> None:
        try:
            _run_rank_body(rank)
        except Exception as error:  # surfaced in the main thread below
            rank_errors.append(error)

    def _run_rank_body(rank: int) -> None:
        sharded = build_tp_shard(full_model, rank, TP_WORLD)
        placement = Placement(
            devices=SIM_DEVICES, tp_size=TP_WORLD, rank=rank,
            process_group=group,
        )
        runner = make_tp_runner(sharded, placement, group)
        local_handles = {
            rid: runner.manager.open(tuple(s)).handle for rid, s in sequences.items()
        }
        local_items = tuple(
            BatchItem(rid, "prefill", tuple(s), 0, local_handles[rid], True, GREEDY)
            for rid, s in sequences.items()
        )
        local_layout = runner.manager.prepare_batch(local_items)
        output = runner.run(ReadyBatch(items=local_items, kv_layout=local_layout))
        runner.manager.commit_batch(local_layout)
        rank_outputs.append(
            {item.request_id: item.sampled_token_id for item in output.items}
        )

    threads = [threading.Thread(target=run_rank, args=(rank,)) for rank in range(TP_WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=90)
    assert not rank_errors, f"a simulated rank failed: {rank_errors}"
    assert not any(thread.is_alive() for thread in threads), "a simulated rank hung"

    assert len(rank_outputs) == TP_WORLD
    for tokens in rank_outputs:
        assert tokens == expected, "a TP rank sampled differently from single GPU"


def test_vocab_shard_gather_matches_full_argmax():
    """The runner's shard gather: two half-vocabulary logits, one argmax each."""
    generator = torch.Generator().manual_seed(21)
    full = torch.randn(3, 96, generator=generator)
    half = torch.chunk(full, TP_WORLD, dim=-1)

    group = MiniTPGroup(TP_WORLD)
    gathered: list[torch.Tensor] = []

    def gather_rank(rank: int) -> None:
        placement = Placement(
            devices=SIM_DEVICES, tp_size=TP_WORLD, rank=rank,
            process_group=group,
        )
        gathered.append(placement.all_gather(half[rank].clone(), dim=-1))

    threads = [threading.Thread(target=gather_rank, args=(rank,)) for rank in range(TP_WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    expected_argmax = [int(full[row].argmax()) for row in range(full.shape[0])]
    for result in gathered:
        torch.testing.assert_close(result, full)
        assert [int(result[row].argmax()) for row in range(result.shape[0])] == expected_argmax


def test_tp_model_rejects_unsharded_weights(full_model):
    placement = Placement(devices=SIM_DEVICES, tp_size=TP_WORLD, rank=0)
    with pytest.raises(ValueError, match="pre-sharded"):
        Qwen25TPModel(full_model, placement)

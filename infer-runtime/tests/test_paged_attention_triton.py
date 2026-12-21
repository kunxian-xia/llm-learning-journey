"""Triton paged attention vs the SDPA reference backend on ragged mixed batches.

GPU-only: the Triton kernel needs CUDA. Where a GPU is absent the whole module
skips, so the rest of the suite still runs on CPU-only machines.

Ground truth is ``ReferenceSDPA`` -- same pool, same batch view, same queries.
Each test drives the real manager (``prepare_batch``/``commit_batch``) so the
kernel sees genuine block tables with fragmented, non-zero block ids and -1
padding, then compares the two backends' outputs row by row.
"""

import pytest
import torch

pytest.importorskip("triton")

from infer_runtime.paged_kv import KVPoolGeometry, PagedKVCacheManager, allocate_kv_pool
from infer_runtime.runner.attention import ReferenceSDPA
from infer_runtime.runner.attention_triton import TritonPagedAttention
from infer_runtime.runner.core import build_batch_view
from infer_runtime.types import BatchItem, SamplingConfig

GREEDY = SamplingConfig(temperature=0.0)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def make_batch(items, manager):
    layout = manager.prepare_batch(tuple(items))
    assert layout is not None, "test batch did not fit the KV pool"
    return layout, build_batch_view(tuple(items), layout)


def compare_backends(pool, view, seed, atol, rtol):
    """Write random K/V once, then compare both backends' attend outputs."""
    torch.manual_seed(seed)
    geometry = pool.geometry
    reference = ReferenceSDPA(pool)
    triton_backend = TritonPagedAttention(pool)
    total = view.input_ids.shape[0]
    for layer in range(geometry.num_layers):
        k = torch.randn(total, geometry.num_kv_heads, geometry.head_dim,
                        device=pool.device, dtype=pool.dtype)
        v = torch.randn(total, geometry.num_kv_heads, geometry.head_dim,
                        device=pool.device, dtype=pool.dtype)
        reference.write_kv(layer, k, v, view.slot_mapping)
        q = torch.randn(total, 2 * geometry.num_kv_heads, geometry.head_dim,
                        device=pool.device, dtype=pool.dtype)
        expected = reference.attend(layer, q, view)
        actual = triton_backend.attend(layer, q, view)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def fresh_pool(dtype, block_size=4, num_blocks=64, num_layers=1):
    geometry = KVPoolGeometry(
        num_layers=num_layers, num_blocks=num_blocks, block_size=block_size,
        num_kv_heads=2, head_dim=32,
    )
    pool = allocate_kv_pool(geometry, torch.device("cuda"), dtype)
    return pool, PagedKVCacheManager(pool)


def prefill(handle, tokens, request_id, before=0, sample=True):
    return BatchItem(
        request_id=request_id, phase="prefill", input_ids=tuple(tokens),
        context_length_before=before, cache_handle=handle,
        sample_next_token=sample, sampling=GREEDY,
    )


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_ragged_mixed_batch_matches_reference(dtype, atol):
    """Fresh prefill, decode and chunked continuation share one batch."""
    pool, manager = fresh_pool(dtype)
    lengths = [37, 1, 12, 1, 23]
    handles = [manager.open(tuple([3] * length)).handle for length in lengths]
    items = [prefill(handles[i], [5] * lengths[i], f"r{i}") for i in range(5)]
    layout, view = make_batch(items, manager)
    compare_backends(pool, view, seed=11, atol=atol, rtol=atol)
    manager.commit_batch(layout)

    # Second batch: every sequence continues, so history > 0 for all rows and
    # blocks were already handed out -- tables are fragmented, not zero-based.
    items = [
        prefill(handles[0], [7, 8, 9], "r0", before=37),        # chunk continuation
        prefill(handles[1], [6], "r1", before=1),               # decode-like single token
        prefill(handles[2], [4] * 10, "r2", before=12),         # another chunk
        prefill(handles[3], [9], "r3", before=1),
        prefill(handles[4], [2] * 30, "r4", before=23),
    ]
    layout, view = make_batch(items, manager)
    compare_backends(pool, view, seed=12, atol=atol, rtol=atol)
    manager.commit_batch(layout)


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_decode_only_batch_matches_reference(dtype, atol):
    """All sequences decode one token over histories of ragged lengths."""
    pool, manager = fresh_pool(dtype)
    # The prompt pass is not compared, so seed the pool with real data first;
    # unallocated-history reads below must see plausible values, not empty-pool
    # garbage that could hold inf/NaN and break the close() comparison.
    pool.k.normal_()
    pool.v.normal_()
    prompts = [5, 33, 61]
    handles = []
    for length in prompts:
        handle = manager.open(tuple([1] * length)).handle
        handles.append(handle)
    first = [
        prefill(handle, [2] * length, f"p{i}")
        for i, (handle, length) in enumerate(zip(handles, prompts))
    ]
    layout, view = make_batch(first, manager)
    manager.commit_batch(layout)  # history written by the reference path

    decode = [
        prefill(handle, [8], f"r{i}", before=length)
        for i, (handle, length) in enumerate(zip(handles, prompts))
    ]
    layout, view = make_batch(decode, manager)
    compare_backends(pool, view, seed=13, atol=atol, rtol=atol)
    manager.commit_batch(layout)


def test_long_history_crosses_many_blocks():
    """A single sequence long enough to wrap several block-table entries."""
    pool, manager = fresh_pool(torch.float16, block_size=4, num_blocks=128)
    # The prompt pass is only booked, never written, so seed the pool: the
    # 100-token history the compared batch attends over must hold real values,
    # not whatever empty-pool memory happens to contain.
    pool.k.normal_()
    pool.v.normal_()
    handle = manager.open((1,)).handle
    layout, view = make_batch([prefill(handle, [2] * 100, "r")], manager)
    manager.commit_batch(layout)
    layout, view = make_batch([prefill(handle, [3] * 20, "r", before=100)], manager)
    compare_backends(pool, view, seed=14, atol=2e-2, rtol=2e-2)
    manager.commit_batch(layout)


def test_rejects_geometry_mismatches():
    pool, _ = fresh_pool(torch.float32)
    backend = TritonPagedAttention(pool)
    q_bad_heads = torch.zeros(3, 3, 32, device="cuda")  # 3 query heads, 2 KV heads
    with pytest.raises(ValueError, match="multiple of the KV heads"):
        backend.attend(0, q_bad_heads, _fake_view(q_bad_heads, pool))
    q_bad_dim = torch.zeros(3, 4, 16, device="cuda")  # head dim 16, pool has 32
    with pytest.raises(ValueError, match="head dim"):
        backend.attend(0, q_bad_dim, _fake_view(q_bad_dim, pool))


def _fake_view(q, pool):
    """Minimal BatchView stand-in carrying just the fields attend reads."""
    from infer_runtime.runner.core import BatchView

    total = q.shape[0]
    return BatchView(
        input_ids=torch.zeros(total, dtype=torch.int64, device="cuda"),
        positions=torch.arange(total, dtype=torch.int64, device="cuda"),
        sample_rows=torch.tensor([total - 1], dtype=torch.int64, device="cuda"),
        slot_mapping=torch.zeros(total, dtype=torch.int64, device="cuda"),
        block_tables=torch.zeros(1, 8, dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor([total], dtype=torch.int32, device="cuda"),
        query_lens=torch.tensor([total], dtype=torch.int32, device="cuda"),
        query_start=torch.tensor([0], dtype=torch.int64, device="cuda"),
    )

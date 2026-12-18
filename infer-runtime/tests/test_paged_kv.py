"""Tests for the minimal paged KV cache manager."""

import pytest
import torch

from infer_runtime.paged_kv import (
    KVPoolGeometry,
    PagedKVCacheManager,
    allocate_kv_pool,
    kv_bytes_per_token,
    map_positions_to_slots,
)
from infer_runtime.types import BatchItem, SamplingConfig


def test_map_positions_to_slots_routes_through_block_table():
    """Position p lives in block p // block_size at offset p % block_size."""
    block_size = 4
    # Logical blocks 0..3 map to physical blocks 7, 2, 9, 0 — deliberately
    # shuffled so a wrong table index cannot look right by accident.
    table = torch.tensor([7, 2, 9, 0], dtype=torch.int32)
    positions = torch.arange(10, dtype=torch.int64)
    slots = map_positions_to_slots(table, positions, block_size)
    expected = [7 * 4 + 0, 7 * 4 + 1, 7 * 4 + 2, 7 * 4 + 3,
                2 * 4 + 0, 2 * 4 + 1, 2 * 4 + 2, 2 * 4 + 3,
                9 * 4 + 0, 9 * 4 + 1]
    assert slots.tolist() == expected
    # Non-contiguous positions map independently of each other.
    sparse = map_positions_to_slots(table, torch.tensor([8, 3, 5]), block_size)
    assert sparse.tolist() == [9 * 4 + 0, 7 * 4 + 3, 2 * 4 + 1]
    # Mapping one position past a block boundary never crosses into padding:
    # only the blocks a position needs are read from the table.
    assert map_positions_to_slots(table[:1], torch.tensor([3]), block_size).tolist() == [7 * 4 + 3]


def make_manager(num_blocks=8, block_size=4, device="cpu"):
    geometry = KVPoolGeometry(
        num_layers=2, num_blocks=num_blocks, block_size=block_size,
        num_kv_heads=2, head_dim=8,
    )
    pool = allocate_kv_pool(geometry, torch.device(device), torch.float32)
    manager = PagedKVCacheManager(pool)
    assert manager.total_blocks == num_blocks
    assert manager.block_size == block_size
    assert manager.free_blocks == num_blocks
    return manager


def make_item(handle, input_ids, context_length_before, request_id="a", phase="prefill"):
    return BatchItem(
        request_id=request_id,
        phase=phase,
        input_ids=tuple(input_ids),
        context_length_before=context_length_before,
        cache_handle=handle,
        sample_next_token=True,
        sampling=SamplingConfig(),
    )


def open_handle(manager, length=4):
    prefix = manager.open(tuple(range(length)))
    assert prefix.matched_tokens == 0
    return prefix.handle


def test_pool_shape_and_bytes_per_token():
    geometry = KVPoolGeometry(num_layers=3, num_blocks=5, block_size=2, num_kv_heads=4, head_dim=16)
    pool = allocate_kv_pool(geometry, torch.device("cpu"), torch.float16)
    assert pool.k.shape == (3, 5, 2, 4, 16)
    assert pool.v.shape == (3, 5, 2, 4, 16)
    assert pool.dtype == torch.float16
    # 2 (K and V) * layers * kv_heads * head_dim * bytes per float16 element
    assert kv_bytes_per_token(geometry, torch.float16) == 2 * 3 * 4 * 16 * 2


def test_prepare_grants_blocks_slots_and_tables():
    manager = make_manager()
    handle_a = open_handle(manager)
    handle_b = open_handle(manager)
    layout = manager.prepare_batch((
        make_item(handle_a, [10, 11, 12, 13, 14], 0, request_id="a"),
        make_item(handle_b, [20, 21, 22], 0, request_id="b"),
    ))
    assert layout is not None
    assert manager.free_blocks == 8 - 3  # two blocks for a, one for b
    assert layout.seq_lens.tolist() == [5, 3]
    assert layout.num_new_tokens.tolist() == [5, 3]
    assert layout.block_tables.shape[0] == 2

    tables = layout.block_tables.tolist()
    slots = layout.slot_mapping.tolist()
    assert len(slots) == 8
    assert len(set(slots)) == 8  # no two batch tokens share a physical slot
    expected = []
    for row, tokens in enumerate([5, 3]):
        for offset in range(tokens):
            expected.append(tables[row][offset // 4] * 4 + offset % 4)
    assert slots == expected
    assert tables[1][1] == -1  # padding past b's single block


def test_prepare_reuses_partial_block_after_commit():
    manager = make_manager()
    handle = open_handle(manager)
    first = manager.prepare_batch((make_item(handle, [1, 2, 3], 0),))
    assert first is not None
    assert manager.free_blocks == 7
    manager.commit_batch(first)

    second = manager.prepare_batch((make_item(handle, [4, 5], 3),))
    assert second is not None
    assert manager.free_blocks == 6  # only one more block for tokens 4 and 5
    tables = second.block_tables.tolist()
    assert tables[0][0] == first.block_tables[0][0].item()  # same first block
    assert second.slot_mapping.tolist() == [
        tables[0][0] * 4 + 3,  # position 3 fills the first block's last slot
        tables[0][1] * 4 + 0,  # position 4 opens the new block
    ]


def test_estimate_matches_prepare():
    manager = make_manager()
    handle = open_handle(manager)
    first = make_item(handle, [1, 2, 3], 0)
    assert manager.estimate_additional_blocks(handle, first) == 1
    layout = manager.prepare_batch((first,))
    assert layout is not None
    assert manager.free_blocks == 7
    manager.commit_batch(layout)
    second = make_item(handle, [4, 5], 3)
    assert manager.estimate_additional_blocks(handle, second) == 1


def test_prepare_is_all_or_nothing():
    manager = make_manager(num_blocks=2, block_size=4)
    handle_a = open_handle(manager)
    handle_b = open_handle(manager)
    handle_c = open_handle(manager)
    combined = manager.prepare_batch((
        make_item(handle_a, [1, 2, 3, 4], 0, request_id="a"),
        make_item(handle_b, [1, 2, 3, 4, 5, 6, 7, 8], 0, request_id="b"),
    ))
    assert combined is None  # 3 blocks needed, 2 free
    assert manager.free_blocks == 2
    layout = manager.prepare_batch((make_item(handle_c, [1, 2, 3, 4], 0, request_id="c"),))
    assert layout is not None
    assert manager.free_blocks == 1


def test_one_batch_in_flight_at_a_time():
    manager = make_manager()
    handle_a = open_handle(manager)
    handle_b = open_handle(manager)
    layout = manager.prepare_batch((make_item(handle_a, [1, 2], 0),))
    with pytest.raises(RuntimeError, match="in flight"):
        manager.prepare_batch((make_item(handle_b, [1], 0, request_id="b"),))
    manager.commit_batch(layout)
    assert manager.prepare_batch((make_item(handle_b, [1], 0, request_id="b"),)) is not None


def test_abort_frees_grant_and_keeps_committed_history():
    manager = make_manager()
    handle = open_handle(manager)
    first = manager.prepare_batch((make_item(handle, [1, 2, 3], 0),))
    manager.commit_batch(first)
    free_after_commit = manager.free_blocks

    second = manager.prepare_batch((make_item(handle, [4, 5], 3),))
    assert manager.free_blocks == free_after_commit - 1
    manager.abort_batch(second)
    assert manager.free_blocks == free_after_commit

    # The committed prefix is untouched: the same continuation prepares again.
    retry = manager.prepare_batch((make_item(handle, [4, 5], 3),))
    assert retry is not None
    assert manager.free_blocks == free_after_commit - 1
    assert len(retry.slot_mapping) == 2


def test_prepare_rejects_bad_items():
    manager = make_manager()
    handle = open_handle(manager)
    with pytest.raises(ValueError, match="empty batch"):
        manager.prepare_batch(())
    with pytest.raises(ValueError, match="empty input"):
        manager.prepare_batch((make_item(handle, [], 0),))
    with pytest.raises(ValueError, match="committed"):
        manager.prepare_batch((make_item(handle, [1], 5),))
    with pytest.raises(ValueError, match="twice"):
        manager.prepare_batch((
            make_item(handle, [1], 0),
            make_item(handle, [2], 0, request_id="b"),
        ))


def test_release_returns_blocks_and_invalidates_handle():
    manager = make_manager(num_blocks=4, block_size=4)
    handle = open_handle(manager)
    layout = manager.prepare_batch((make_item(handle, [1, 2, 3, 4], 0),))
    manager.commit_batch(layout)
    assert manager.free_blocks == 3

    pending = manager.prepare_batch((make_item(handle, [5], 4, phase="decode"),))
    with pytest.raises(RuntimeError, match="in flight"):
        manager.release(handle)
    manager.abort_batch(pending)
    manager.release(handle)
    assert manager.free_blocks == 4
    with pytest.raises(ValueError):
        manager.estimate_additional_blocks(handle, make_item(handle, [9], 4))


def test_prepare_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    manager = make_manager(device="cuda")
    handle = open_handle(manager)
    layout = manager.prepare_batch((make_item(handle, [1, 2, 3, 4, 5], 0),))
    assert layout is not None
    assert layout.block_tables.device.type == "cuda"
    assert layout.slot_mapping.device.type == "cuda"
    assert layout.slot_mapping.numel() == 5
    assert int(layout.seq_lens[0]) == 5

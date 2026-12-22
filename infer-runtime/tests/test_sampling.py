"""Tests for per-request batch sampling."""

import pytest
import torch
from infer_runtime.runner.sampling import sample_tokens
from infer_runtime.types import SamplingConfig


def rows(values):
    return torch.tensor(values, dtype=torch.float32)


GREEDY = SamplingConfig(temperature=0.0)


def test_greedy_picks_argmax():
    assert sample_tokens(rows([[0.1, 5.0, 2.0]]), [GREEDY], ["r"], [0]) == [1]


def test_greedy_tie_picks_lowest_id():
    assert sample_tokens(rows([[3.0, 3.0, 1.0]]), [GREEDY], ["r"], [0]) == [0]


def test_top_k_one_matches_greedy():
    config = SamplingConfig(temperature=1.0, top_k=1)
    assert sample_tokens(rows([[0.1, 5.0, 2.0]]), [config], ["r"], [0]) == [1]


def test_top_p_tiny_keeps_leading_token():
    config = SamplingConfig(temperature=1.0, top_p=0.3)
    assert sample_tokens(rows([[10.0, 0.0, 0.0]]), [config], ["r"], [0]) == [0]


def test_top_p_one_spreads_over_tied_tokens():
    seen = set()
    for seed in range(1, 21):
        config = SamplingConfig(temperature=1.0, top_p=1.0, seed=seed)
        seen.add(sample_tokens(rows([[0.0, 0.0]]), [config], ["r"], [0])[0])
    assert seen == {0, 1}


def test_seeded_rows_are_reproducible_and_batch_invariant():
    batch = rows([
        [2.0, 0.0, 0.5],
        [0.0, 0.0, 5.0],
        [1.0, 3.0, 0.0],
    ])
    configs = [
        SamplingConfig(temperature=1.0, seed=11),
        GREEDY,
        SamplingConfig(temperature=1.0, seed=3),
    ]
    ids = ["a", "b", "c"]
    steps = [4, 0, 1]
    tokens = sample_tokens(batch, configs, ids, steps)
    assert tokens[1] == 2  # the greedy row is unaffected by its neighbours
    assert sample_tokens(batch, configs, ids, steps) == tokens
    for row in (0, 2):
        alone = sample_tokens(batch[row : row + 1], [configs[row]], [ids[row]], [steps[row]])
        assert alone == [tokens[row]]


def test_unseeded_draws_run_and_stay_in_range():
    config = SamplingConfig(temperature=1.0)  # seed 0: global generator
    token = sample_tokens(rows([[0.0, 0.0, 0.0]]), [config], ["r"], [0])[0]
    assert 0 <= token < 3


@pytest.mark.parametrize(
    "logits, config",
    [
        (rows([[1.0, 0.0]]), SamplingConfig(temperature=-0.5)),
        (rows([[1.0, 0.0]]), SamplingConfig(temperature=1.0, top_p=0.0)),
        (rows([[1.0, 0.0]]), SamplingConfig(temperature=1.0, top_p=1.5)),
        (rows([[1.0, 0.0]]), SamplingConfig(temperature=1.0, top_k=-1)),
        (rows([[1.0, 0.0]]), SamplingConfig(temperature=1.0, top_k=3)),
        (rows([[float("nan"), 0.0]]), SamplingConfig(temperature=1.0)),
        (rows([[float("inf"), 0.0]]), GREEDY),
    ],
)
def test_rejects_invalid_inputs(logits, config):
    with pytest.raises(ValueError):
        sample_tokens(logits, [config], ["r"], [0])


def test_rejects_malformed_batches():
    with pytest.raises(ValueError):
        sample_tokens(rows([[1.0, 0.0]])[0], [GREEDY], ["r"], [0])  # 1D logits
    with pytest.raises(ValueError):
        sample_tokens(torch.empty(0, 2), [GREEDY], ["r"], [0])  # no rows
    with pytest.raises(ValueError):
        sample_tokens(rows([[1.0, 0.0], [0.0, 1.0]]), [GREEDY], ["a"], [0])  # wrong lengths

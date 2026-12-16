"""Mixed-batch runner tests against Hugging Face full forwards on a tiny config."""

import infer_runtime.runner.core as core_module
import pytest
import torch
from infer_runtime.paged_kv import KVPoolGeometry, allocate_kv_pool
from infer_runtime.runner import make_qwen25_runner
from infer_runtime.runner.sampling import sample_tokens as real_sample_tokens
from infer_runtime.types import BatchItem, ReadyBatch, SamplingConfig
from transformers import Qwen2Config, Qwen2ForCausalLM

GREEDY = SamplingConfig(temperature=0.0)
SYSTEM = [4, 12, 20, 7]


def tiny_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        attention_dropout=0.0,
    )


def qwen25_7b_config() -> Qwen2Config:
    """Qwen2.5-7B's architecture with a small vocabulary for CPU-testable weights.

    Matches the released checkpoint (Qwen/Qwen2.5-7B config.json) in every
    dimension that shapes the runner: 28 layers, GQA 28:4, head_dim 128,
    128-block context. Only the vocabulary is cut (152064 -> 8192) so the
    embedding/lm_head tensors stay small; head_dim is implied 128 by
    3584/28 in the released model, so it is passed explicitly here.
    """
    return Qwen2Config(
        vocab_size=8192,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=1024,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
    )


@pytest.fixture
def model() -> Qwen2ForCausalLM:
    torch.manual_seed(7)
    return Qwen2ForCausalLM(tiny_config()).eval()


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Capture the logits each run hands to sampling, then sample normally."""
    captured: dict = {}

    def wrapper(logits, configs, request_ids, steps):
        captured.setdefault("logits", []).append(logits.detach().clone())
        captured.setdefault("ids", []).append(list(request_ids))
        return real_sample_tokens(logits, configs, request_ids, steps)

    monkeypatch.setattr(core_module, "sample_tokens", wrapper)
    return captured


class Harness:
    """Drives open -> prepare -> run -> commit for hand-built batch items."""

    def __init__(self, model: Qwen2ForCausalLM, num_blocks: int = 32, block_size: int = 4,
                 device: str = "cpu"):
        self.model = model
        if device != "cpu":
            parameter = next(model.parameters())
            if parameter.device.type != device:
                raise ValueError("model must already live on the requested device")
        self.runner = make_qwen25_runner(model, num_blocks=num_blocks, block_size=block_size)
        self.manager = self.runner.manager

    def open(self, prompt: list[int]):
        return self.manager.open(tuple(prompt)).handle

    def run(self, items: list[BatchItem]):
        layout = self.manager.prepare_batch(tuple(items))
        assert layout is not None, "test batch did not fit the KV pool"
        batch = ReadyBatch(items=tuple(items), kv_layout=layout)
        output = self.runner.run(batch)
        self.manager.commit_batch(layout)
        return output


def prefill_item(handle, prompt, request_id, sample=True, sampling=GREEDY):
    return BatchItem(
        request_id=request_id, phase="prefill", input_ids=tuple(prompt),
        context_length_before=0, cache_handle=handle,
        sample_next_token=sample, sampling=sampling,
    )


def decode_item(handle, token, context_before, request_id, sampling=GREEDY):
    return BatchItem(
        request_id=request_id, phase="decode", input_ids=(token,),
        context_length_before=context_before, cache_handle=handle,
        sample_next_token=True, sampling=sampling,
    )


def hf_next_logits(model: Qwen2ForCausalLM, sequence: list[int]) -> torch.Tensor:
    device = next(model.parameters()).device
    with torch.inference_mode():
        return model(torch.tensor([sequence], device=device)).logits[0, -1]


def test_shared_prefix_batch_matches_hf_and_single_request(model, capture):
    """Two requests share a system prompt but have different user tokens."""
    sequences = {"a": SYSTEM + [9, 13], "b": SYSTEM + [5, 6, 2]}

    alone = {}
    for request_id, sequence in sequences.items():
        harness = Harness(model)
        output = harness.run([prefill_item(harness.open(sequence), sequence, request_id)])
        alone[request_id] = output.items[0].sampled_token_id

    reference = {
        request_id: int(hf_next_logits(model, sequence).argmax())
        for request_id, sequence in sequences.items()
    }
    assert alone == reference

    together = Harness(model)
    handles = {request_id: together.open(sequence) for request_id, sequence in sequences.items()}
    output = together.run([
        prefill_item(handles["a"], sequences["a"], "a"),
        prefill_item(handles["b"], sequences["b"], "b"),
    ])
    batched = {item.request_id: item.sampled_token_id for item in output.items}
    assert batched == reference  # batching must not change any request's token
    assert batched == alone

    logits_rows = capture["logits"][-1]
    for row, request_id in enumerate(capture["ids"][-1]):
        torch.testing.assert_close(
            logits_rows[row], hf_next_logits(model, sequences[request_id]),
            rtol=1e-5, atol=1e-5,
        )


def test_decode_continuation_matches_hf_each_step(model, capture):
    prompt = [4, 12, 20]
    harness = Harness(model)
    handle = harness.open(prompt)
    output = harness.run([prefill_item(handle, prompt, "r")])
    current = output.items[0].sampled_token_id

    sequence = list(prompt)
    for _ in range(3):
        output = harness.run([
            decode_item(handle, current, context_before=len(sequence), request_id="r"),
        ])
        sequence.append(current)
        current = output.items[0].sampled_token_id
        expected = hf_next_logits(model, sequence)
        assert int(expected.argmax()) == current
        torch.testing.assert_close(capture["logits"][-1][0], expected, rtol=1e-5, atol=1e-5)
    assert len(sequence) == 6  # three prompt tokens plus three committed decode steps


def test_mixed_prefill_and_decode_in_one_batch(model, capture):
    prompt_a = [4, 12, 20]
    harness = Harness(model)
    handle_a = harness.open(prompt_a)
    first = harness.run([prefill_item(handle_a, prompt_a, "a")]).items[0].sampled_token_id

    prompt_b = [5, 6, 2, 9]
    handle_b = harness.open(prompt_b)
    output = harness.run([
        decode_item(handle_a, first, context_before=len(prompt_a), request_id="a"),
        prefill_item(handle_b, prompt_b, "b"),
    ])

    expected_a = hf_next_logits(model, prompt_a + [first])
    expected_b = hf_next_logits(model, prompt_b)
    assert int(expected_a.argmax()) == output.items[0].sampled_token_id
    assert int(expected_b.argmax()) == output.items[1].sampled_token_id
    rows = {request_id: row for row, request_id in enumerate(capture["ids"][-1])}
    torch.testing.assert_close(capture["logits"][-1][rows["a"]], expected_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(capture["logits"][-1][rows["b"]], expected_b, rtol=1e-5, atol=1e-5)


def test_chunked_prefill_equals_single_chunk(model, capture):
    sequence = [4, 12, 20, 7, 9, 13, 2]
    harness = Harness(model)
    handle = harness.open(sequence)
    partial = harness.run([BatchItem(
        request_id="r", phase="prefill", input_ids=tuple(sequence[:3]),
        context_length_before=0, cache_handle=handle, sample_next_token=False, sampling=GREEDY,
    )])
    assert partial.items[0].sampled_token_id is None  # a partial prefill samples nothing

    output = harness.run([BatchItem(
        request_id="r", phase="prefill", input_ids=tuple(sequence[3:]),
        context_length_before=3, cache_handle=handle, sample_next_token=True, sampling=GREEDY,
    )])
    expected = hf_next_logits(model, sequence)
    torch.testing.assert_close(capture["logits"][-1][0], expected, rtol=1e-5, atol=1e-5)

    whole = Harness(model)
    one_shot = whole.run([prefill_item(whole.open(sequence), sequence, "r")]).items[0]
    assert output.items[0].sampled_token_id == one_shot.sampled_token_id


def test_blocks_not_at_pool_start_still_match_hf(model):
    """A spacer request occupies the first blocks so the tested blocks are fragmented."""
    harness = Harness(model)
    spacer = harness.open([1] * 8)
    harness.run([prefill_item(spacer, [1] * 8, "spacer")])

    sequence = [4, 12, 20, 7, 9, 13, 2, 5]
    handle = harness.open(sequence)
    output = harness.run([prefill_item(handle, sequence, "r")])
    assert int(hf_next_logits(model, sequence).argmax()) == output.items[0].sampled_token_id


def test_seeded_sampling_is_batch_invariant(model):
    """A seeded request draws the same token whether it runs alone or with company."""
    sequence = SYSTEM + [9, 13]
    seeded = SamplingConfig(temperature=1.0, top_k=20, seed=5)

    alone = Harness(model)
    token = alone.run([prefill_item(alone.open(sequence), sequence, "r", sampling=seeded)])
    token = token.items[0].sampled_token_id
    assert isinstance(token, int)

    for _ in range(3):
        together = Harness(model)
        filler = [3, 8, 15]
        output = together.run([
            prefill_item(together.open(sequence), sequence, "r", sampling=seeded),
            prefill_item(together.open(filler), filler, "other", sampling=GREEDY),
        ])
        assert output.items[0].sampled_token_id == token


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_mixed_batch_on_cuda():
    torch.manual_seed(7)
    device = torch.device("cuda")
    cuda_model = Qwen2ForCausalLM(tiny_config()).eval().to(device)
    sequences = {"a": SYSTEM + [9, 13], "b": SYSTEM + [5, 6, 2]}
    harness = Harness(cuda_model, device="cuda")
    handles = {request_id: harness.open(s) for request_id, s in sequences.items()}
    output = harness.run([
        prefill_item(handles["a"], sequences["a"], "a"),
        prefill_item(handles["b"], sequences["b"], "b"),
    ])
    tokens = {item.request_id: item.sampled_token_id for item in output.items}
    reference = {
        request_id: int(hf_next_logits(cuda_model, sequence).argmax())
        for request_id, sequence in sequences.items()
    }
    assert tokens == reference


@pytest.fixture
def real_model() -> Qwen2ForCausalLM:
    torch.manual_seed(11)
    return Qwen2ForCausalLM(qwen25_7b_config()).eval()


def test_7b_geometry_shared_prefix_batch_on_cpu(real_model):
    """Qwen2.5-7B's exact attention geometry (GQA 28:4, head_dim 128, 28 layers).

    Random weights, so only self-consistency is asserted: each request must
    produce the same token alone as in a shared-prefix batch, matching the
    plain forward argmax. Short sequences keep 28 layers x 3584 hidden on CPU.
    """
    sequences = {
        "a": [101, 202, 303, 404, 505, 606],
        "b": [101, 202, 303, 404, 111, 222, 333],
    }
    harness = Harness(real_model, num_blocks=16, block_size=4)
    handles = {rid: harness.open(s) for rid, s in sequences.items()}
    output = harness.run([
        prefill_item(handles["a"], sequences["a"], "a"),
        prefill_item(handles["b"], sequences["b"], "b"),
    ])
    tokens = {item.request_id: item.sampled_token_id for item in output.items}
    for rid, sequence in sequences.items():
        expected = int(hf_next_logits(real_model, sequence).argmax())
        assert tokens[rid] == expected, rid
    assert real_model.config.num_key_value_heads == 4
    assert real_model.model.layers[0].self_attn.head_dim == 128


def test_7b_geometry_chunked_prefill_and_decode_on_cpu(real_model):
    """Chunked prefill plus a decode continuation at 7B geometry on CPU."""
    sequence = [7, 14, 21, 28, 35, 42, 49, 56]
    harness = Harness(real_model, num_blocks=16, block_size=4)
    handle = harness.open(sequence)
    partial = harness.run([BatchItem(
        request_id="r", phase="prefill", input_ids=tuple(sequence[:5]),
        context_length_before=0, cache_handle=handle,
        sample_next_token=False, sampling=GREEDY,
    )])
    assert partial.items[0].sampled_token_id is None
    output = harness.run([BatchItem(
        request_id="r", phase="prefill", input_ids=tuple(sequence[5:]),
        context_length_before=5, cache_handle=handle,
        sample_next_token=True, sampling=GREEDY,
    )])
    assert output.items[0].sampled_token_id == int(hf_next_logits(real_model, sequence).argmax())

    first = output.items[0].sampled_token_id
    decode = harness.run([
        decode_item(handle, first, context_before=len(sequence), request_id="r"),
    ])
    follow = sequence + [first]
    assert decode.items[0].sampled_token_id == int(hf_next_logits(real_model, follow).argmax())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_7b_geometry_mixed_batch_on_cuda():
    """The same mixed-batch scenario at 7B geometry on the GPU, with longer
    sequences (64/97 tokens) than CPU can afford. Half precision: the 7B
    architecture in fp32 random weights (about 28 GiB) exceeds the card.
    """
    torch.manual_seed(11)
    device = torch.device("cuda")
    cuda_model = Qwen2ForCausalLM(qwen25_7b_config()).eval().to(torch.float16).to(device)
    shared = [500 + i for i in range(48)]
    sequences = {
        "a": shared + [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1222, 1333, 1444,
                       1555, 1666],
        "b": shared + [11, 22] + [700 + i for i in range(47)],
    }
    harness = Harness(cuda_model, num_blocks=64, block_size=16, device="cuda")
    handles = {rid: harness.open(s) for rid, s in sequences.items()}
    output = harness.run([
        prefill_item(handles["a"], sequences["a"], "a"),
        prefill_item(handles["b"], sequences["b"], "b"),
    ])
    tokens = {item.request_id: item.sampled_token_id for item in output.items}
    for rid, sequence in sequences.items():
        assert tokens[rid] == int(hf_next_logits(cuda_model, sequence).argmax()), rid


def test_runner_rejects_bad_batches(model):
    harness = Harness(model)
    handle = harness.open([4, 12, 20])
    layout = harness.manager.prepare_batch((prefill_item(handle, [96], "r"),))
    with pytest.raises(ValueError, match="vocabulary"):
        harness.runner.run(ReadyBatch(
            items=(prefill_item(handle, [97], "r"),), kv_layout=layout,
        ))
    harness.manager.abort_batch(layout)  # the failed run never committed

    harness = Harness(model)
    handle = harness.open([4, 12, 20])
    layout = harness.manager.prepare_batch((prefill_item(handle, [4], "r"),))
    with pytest.raises(ValueError, match="match the batch items"):
        harness.runner.run(ReadyBatch(
            items=(prefill_item(handle, [4, 12], "r"),), kv_layout=layout,
        ))


def test_runner_requires_matching_pool(model):
    geometry = KVPoolGeometry(
        num_layers=3, num_blocks=8, block_size=4,
        num_kv_heads=2, head_dim=16,
    )
    parameter = next(model.parameters())
    pool = allocate_kv_pool(geometry, parameter.device, parameter.dtype)
    from infer_runtime.runner.qwen25 import validate_qwen25_pool

    with pytest.raises(ValueError, match="layer count"):
        validate_qwen25_pool(model, pool)
    pool = allocate_kv_pool(
        KVPoolGeometry(num_layers=2, num_blocks=8, block_size=4, num_kv_heads=3, head_dim=16),
        parameter.device, parameter.dtype,
    )
    with pytest.raises(ValueError, match="head count"):
        validate_qwen25_pool(model, pool)

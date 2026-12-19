"""Text-to-text integration coverage with a cached Qwen2.5-0.5B checkpoint."""

from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from infer_runtime.runner import make_qwen25_runner
from infer_runtime.types import BatchItem, ReadyBatch, SamplingConfig
from transformers import AutoTokenizer, Qwen2ForCausalLM


MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"

PROMPTS = (
    "Name a planet.",
    "What is 7 × 6?",
    "Translate: 再见",
    "Write a haiku.",
    "A courier arrives just before dawn with a letter addressed to the former lighthouse keeper. "
    "Continue the story in two sentences.",
    "The garden has three raised beds, two rain barrels, and a patch that gets sun only in the morning. "
    "Suggest where to plant tomatoes and explain why.",
    "Compare the cost of buying four train tickets at twelve dollars each with the cost of renting "
    "a car for thirty dollars plus eighteen dollars for fuel. Show your arithmetic.",
    "A baker starts with 500 grams of flour and uses half of it for a loaf. She uses 75 grams more "
    "for rolls and saves the rest for tomorrow. How much flour does she have left?",
)


@torch.inference_mode()
def test_mixed_batch_from_text_to_text():
    cache_command = f"hf download {MODEL_ID} --revision {MODEL_REVISION}"
    try:
        checkpoint = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"Cache the checkpoint with: {cache_command}")
    if not all((checkpoint / name).is_file() for name in ("config.json", "model.safetensors", "tokenizer.json")):
        pytest.skip(f"Complete the cached checkpoint with: {cache_command}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    input_ids = tokenizer(list(PROMPTS), add_special_tokens=False).input_ids
    assert tokenizer.batch_decode(input_ids, clean_up_tokenization_spaces=False) == list(PROMPTS)
    prompts = [tuple(ids) for ids in input_ids]

    chunk_size = 16
    max_new_tokens = 3
    block_size = 16
    assert max(map(len, prompts[:4])) <= chunk_size < min(map(len, prompts[4:]))
    num_blocks = sum((len(prompt) + max_new_tokens - 1 + block_size - 1) // block_size for prompt in prompts)
    runner = make_qwen25_runner(model, num_blocks=num_blocks, block_size=block_size)
    handles = [runner.manager.open(prompt).handle for prompt in prompts]
    sampling = SamplingConfig(temperature=0.0)
    cursors = [0] * len(prompts)
    generated = [[] for _ in prompts]
    saw_mixed_batch = False

    # Construct batches in the test. Each iteration gives active requests either
    # their next prompt chunk or one decode token from the previous iteration.
    while any(len(tokens) < max_new_tokens for tokens in generated):
        items = []
        for index, prompt in enumerate(prompts):
            if len(generated[index]) == max_new_tokens:
                continue
            cursor = cursors[index]
            if cursor < len(prompt):
                input_ids = prompt[cursor : cursor + chunk_size]
                sample = cursor + len(input_ids) == len(prompt)
                phase = "prefill"
            else:
                input_ids = (generated[index][-1],)
                sample = True
                phase = "decode"
            items.append(BatchItem(str(index), phase, input_ids, cursor, handles[index], sample, sampling))

        batch_items = tuple(items)
        saw_mixed_batch |= {item.phase for item in batch_items} == {"prefill", "decode"}
        layout = runner.manager.prepare_batch(batch_items)
        assert layout is not None
        outputs = runner.run(ReadyBatch(batch_items, layout)).items
        runner.manager.commit_batch(layout)
        assert [output.request_id for output in outputs] == [item.request_id for item in batch_items]
        for item, output in zip(batch_items, outputs):
            index = int(output.request_id)
            cursors[index] += len(item.input_ids)
            if item.sample_next_token:
                assert output.sampled_token_id is not None
                generated[index].append(output.sampled_token_id)
                if len(generated[index]) == max_new_tokens:
                    runner.manager.release(handles[index])
            else:
                assert output.sampled_token_id is None

    assert saw_mixed_batch
    assert runner.manager.free_blocks == num_blocks

    # Compare against independent, unbatched full-context Hugging Face forwards.
    expected = []
    for prompt in prompts:
        sequence = list(prompt)
        for _ in range(max_new_tokens):
            logits = model(torch.tensor([sequence]), use_cache=False).logits[0, -1]
            sequence.append(int(logits.argmax()))
        expected.append(sequence[len(prompt):])

    assert generated == expected
    text = tokenizer.batch_decode(generated, skip_special_tokens=True)
    assert all(text)
    assert text == [tokenizer.decode(tokens, skip_special_tokens=True) for tokens in expected]

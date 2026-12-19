"""Text-to-text integration coverage with a cached Qwen2.5-0.5B-Instruct checkpoint."""

from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from infer_runtime.runner import make_qwen25_runner
from infer_runtime.types import BatchItem, ReadyBatch, SamplingConfig
from transformers import AutoTokenizer, Qwen2ForCausalLM


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

PROMPTS = (
    "What is 17 + 25? Answer in one sentence.",
    "Translate “good morning” into Spanish.",
    "Write a three-line poem about rain.",
    "List three colors, separated by commas.",
    "A community library will close on Thursday morning while workers repair the front door. "
    "It will reopen at noon, and books can still be returned through the side slot. "
    "Write a short notice for visitors that includes the closure, reopening time, and return instructions.",
    "Mina finds a brass key tucked under a loose floorboard in her grandmother's kitchen. "
    "A note tied to the key says that it opens something in the garden. "
    "Continue the story in two sentences and reveal what the key opens.",
    "A school orders six boxes of twelve pencils for an art class. The teacher gives three pencils "
    "to each of eighteen students and puts the unused pencils in a drawer. "
    "How many pencils are left? Show the calculation in one or two sentences.",
    "A traveler is at the train station and needs to get to the museum. The museum is two blocks east "
    "of the station, across the street from a bakery. Write simple directions in Spanish, "
    "followed by a one-sentence English translation.",
)


@torch.inference_mode()
def test_mixed_batch_from_text_to_text():
    cache_command = f"hf download {MODEL_ID} --revision {MODEL_REVISION}"
    try:
        checkpoint = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"Cache the checkpoint with: {cache_command}")
    required_files = (
        "config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    )
    if not all((checkpoint / name).is_file() for name in required_files):
        pytest.skip(f"Complete the cached checkpoint with: {cache_command}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    messages = [[{"role": "user", "content": prompt}] for prompt in PROMPTS]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(formatted, add_special_tokens=False).input_ids
    assert tokenizer.batch_decode(input_ids, clean_up_tokenization_spaces=False) == formatted
    prompts = [tuple(ids) for ids in input_ids]

    chunk_size = max(map(len, prompts[:4]))
    max_new_tokens = 128
    block_size = 16
    assert chunk_size < min(map(len, prompts[4:]))
    eos_token_ids = model.generation_config.eos_token_id
    stop_ids = {eos_token_ids} if isinstance(eos_token_ids, int) else set(eos_token_ids)
    num_blocks = sum((len(prompt) + max_new_tokens - 1 + block_size - 1) // block_size for prompt in prompts)
    runner = make_qwen25_runner(model, num_blocks=num_blocks, block_size=block_size)
    handles = [runner.manager.open(prompt).handle for prompt in prompts]
    sampling = SamplingConfig(temperature=0.0)
    cursors = [0] * len(prompts)
    generated = [[] for _ in prompts]
    finished: set[int] = set()
    saw_mixed_batch = False

    # Construct batches in the test. Each iteration gives active requests either
    # their next prompt chunk or one decode token from the previous iteration.
    while len(finished) < len(prompts):
        items = []
        for index, prompt in enumerate(prompts):
            if index in finished:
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
                if output.sampled_token_id in stop_ids or len(generated[index]) == max_new_tokens:
                    finished.add(index)
                    runner.manager.release(handles[index])
            else:
                assert output.sampled_token_id is None

    assert saw_mixed_batch
    assert runner.manager.free_blocks == num_blocks
    assert any(len(tokens) > 3 for tokens in generated)

    # Compare with unbatched Hugging Face decoding using its own KV cache.
    expected = []
    for prompt in prompts:
        next_input = torch.tensor([prompt])
        past_key_values = None
        continuation = []
        for _ in range(max_new_tokens):
            output = model(next_input, past_key_values=past_key_values, use_cache=True, logits_to_keep=1)
            token_id = int(output.logits[0, -1].argmax())
            continuation.append(token_id)
            if token_id in stop_ids:
                break
            next_input = torch.tensor([[token_id]])
            past_key_values = output.past_key_values
        expected.append(continuation)

    assert generated == expected
    text = tokenizer.batch_decode(generated, skip_special_tokens=True)
    assert all(text)
    assert text == [tokenizer.decode(tokens, skip_special_tokens=True) for tokens in expected]

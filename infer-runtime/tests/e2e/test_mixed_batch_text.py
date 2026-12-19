"""Text-to-text integration coverage for the mixed-batch Qwen2.5 runner."""

import torch
from infer_runtime.runner import make_qwen25_runner
from infer_runtime.types import BatchItem, ReadyBatch, SamplingConfig
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import Qwen2Config, Qwen2ForCausalLM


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
    # A real byte-level tokenizer with a fixed offline vocabulary keeps the test download-free.
    vocabulary = {symbol: index for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    prompts = [tuple(encoding.ids) for encoding in tokenizer.encode_batch(list(PROMPTS))]
    assert tokenizer.decode_batch([list(prompt) for prompt in prompts]) == list(PROMPTS)

    chunk_size = 32
    max_new_tokens = 3
    block_size = 16
    assert max(map(len, prompts[:4])) <= chunk_size < min(map(len, prompts[4:]))
    config = Qwen2Config(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max(map(len, prompts)) + max_new_tokens,
        attention_dropout=0.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = Qwen2ForCausalLM(config).eval()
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
    text = tokenizer.decode_batch(generated)
    assert all(text)
    assert text == [tokenizer.decode(tokens) for tokens in expected]

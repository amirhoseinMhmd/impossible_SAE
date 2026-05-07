import gc
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import get_gpt2_tokenizer_with_markers, MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

device = "cuda" if torch.cuda.is_available() else "cpu"

_MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]


def load_translation_model(model_name):
    tokenizer = get_gpt2_tokenizer_with_markers(_MARKERS)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device).eval()
    return tokenizer, model


def recover_batch(model, tokenizer, texts, max_new_tokens=100):
    prompts = [f"Fix this text: {t}\nCorrected:" for t in texts]
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
    ).to(device)

    # Guard: flag any input IDs that exceed the model's embedding table size.
    # The recovery tokenizer adds 3 marker special tokens (vocab = GPT-2 50257 + 3 = 50260),
    # but the observer / SAE expect the GPT-2 vocab (0-50256). If a marker ID slips
    # through to a model whose embedding table is smaller it triggers a CUDA
    # device-side assert (vectorized_gather_kernel OOB) that surfaces asynchronously.
    model_vocab = model.config.vocab_size
    max_id = int(inputs["input_ids"].max())
    if max_id >= model_vocab:
        bad_ids = inputs["input_ids"][inputs["input_ids"] >= model_vocab].unique().tolist()
        raise RuntimeError(
            f"recover_batch: input contains token IDs {bad_ids} which are >= "
            f"model vocab size {model_vocab}. "
            "Marker tokens in the prompt were not stripped before tokenisation."
        )

    input_len = inputs["input_ids"].shape[1]
    max_new = min(max_new_tokens, 1024 - input_len - 1)
    if max_new <= 0:
        return [""] * len(texts)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Force any pending device-side asserts (e.g. embedding OOB) to surface here
    # rather than at an unrelated CUDA call later in the pipeline.
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    decoded = tokenizer.batch_decode(out, skip_special_tokens=False)
    cleaned = []
    for d in decoded:
        tail = d.split("Corrected:", 1)[-1]
        tail = tail.split("<|endoftext|>")[0]
        cleaned.append(tail.strip())
    return cleaned


def unload(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()

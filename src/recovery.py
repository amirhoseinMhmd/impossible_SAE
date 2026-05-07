import gc
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import get_gpt2_tokenizer_with_markers, MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

device = "cuda" if torch.cuda.is_available() else "cpu"

_MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]

# GPT-2's maximum context window
_GPT2_MAX_POSITIONS = 1024


def load_translation_model(model_name):
    tokenizer = get_gpt2_tokenizer_with_markers(_MARKERS)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device).eval()
    return tokenizer, model


def recover_batch(model, tokenizer, texts):
    """Recover a batch of perturbed texts.

    Matches the supervisor's process_single_chunk() generation settings:
    - No input truncation (supervisor uses chunking instead; we keep full input)
    - max_new_tokens = max across batch of (len(input_tokens) + 5)
    - min_new_tokens = min across batch of (len(input_tokens) - 5), clamped to 1
    - do_sample=True, temperature=0.3
    - skip_special_tokens=True in decode

    The supervisor processes one sentence at a time; we batch for efficiency.
    Per-sample max/min new token counts are approximated by taking the
    batch-wide max and min respectively.
    """
    prompts = [f"Fix this text: {t}\nCorrected:" for t in texts]

    # Tokenize without truncation — matches supervisor's approach.
    # Very long sequences (> ~900 tokens) may be slow, but truncating silently
    # changes the input the model sees, which diverges from the supervisor.
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=False,
    ).to(device)

    # Guard: flag any input IDs that exceed the model's embedding table size.
    model_vocab = model.config.vocab_size
    max_id = int(inputs["input_ids"].max())
    if max_id >= model_vocab:
        bad_ids = inputs["input_ids"][inputs["input_ids"] >= model_vocab].unique().tolist()
        raise RuntimeError(
            f"recover_batch: input contains token IDs {bad_ids} which are >= "
            f"model vocab size {model_vocab}. "
            "Marker tokens in the prompt were not stripped before tokenisation."
        )

    input_len = inputs["input_ids"].shape[1]  # padded length (worst-case sequence)
    max_positions = getattr(model.config, "max_position_embeddings", _GPT2_MAX_POSITIONS)

    if input_len >= max_positions:
        # Entire batch is too long even without generating anything — skip it.
        print(f"  Warning: batch input length {input_len} >= max_positions {max_positions}; "
              "returning empty strings for this batch.")
        return [""] * len(texts)

    # Compute per-sample token counts (supervisor bases new-token budget on
    # the length of just the perturbed text, not the full prompt).
    text_lengths = [len(tokenizer.encode(t)) for t in texts]
    # max_new is hard-capped by the remaining position budget so we never
    # exceed the model's context window (which would cause a position-embedding
    # OOB → vectorized_gather_kernel assert on the GPU).
    max_new = min(max(text_lengths) + 5, max_positions - input_len - 1)
    # min_new must never exceed max_new — if it did, the generation loop would
    # be forced to produce more tokens than the position budget allows.
    min_new = min(max(1, min(text_lengths) - 5), max_new)

    if max_new <= 0:
        return [""] * len(texts)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            min_new_tokens=min_new,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Force any pending device-side asserts (e.g. embedding OOB) to surface here
    # rather than at an unrelated CUDA call later in the pipeline.
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # skip_special_tokens=True matches supervisor's decode call and automatically
    # strips marker tokens (🅁, 🅂, 🄿) from the output.
    decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
    cleaned = []
    for d in decoded:
        if "Corrected:" in d:
            tail = d.split("Corrected:", 1)[-1]
        else:
            tail = d
        cleaned.append(tail.strip())
    return cleaned


def unload(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()

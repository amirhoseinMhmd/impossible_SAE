import gc
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import get_gpt2_tokenizer_with_markers, MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

device = "cuda" if torch.cuda.is_available() else "cpu"

_MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]

# GPT-2's maximum context window
_GPT2_MAX_POSITIONS = 1024

# Maps model vocab size → the marker list used when fine-tuning that model.
# Mirrors the supervisor's per-perturbation tokenizer setup in utils.py:
#   localShuffle  base: plain GPT-2                                            → 50257
#   partialReverse base: get_gpt2_tokenizer_with_markers([MARKER_REV])         → 50258
#   wordHop       base: get_gpt2_tokenizer_with_markers([HOP_SING, HOP_PLUR]) → 50259
_VOCAB_SIZE_TO_MARKERS = {
    50257: [],                                   # localShuffle — no markers
    50258: [MARKER_REV],                         # partialReverse
    50259: [MARKER_HOP_SING, MARKER_HOP_PLUR],  # wordHop
}


def load_translation_model(model_name: str):
    """Load a recovery model with the tokenizer that matches its training vocab.

    The supervisor fine-tuned each model from a different base:
      - localShuffle  base vocab 50257 (no added markers)
      - partialReverse base vocab 50258 (MARKER_REV at 50257)
      - wordHop       base vocab 50259 (HOP_SING at 50257, HOP_PLUR at 50258)

    Using a universal 50260-vocab tokenizer and then resizing the embedding
    table adds randomly-initialised rows that pollute the generation
    distribution.  Instead we detect the model's true vocab size from its
    config and build a matching tokenizer — no resize needed.
    """
    cfg = AutoConfig.from_pretrained(model_name)
    model_vocab_size = cfg.vocab_size

    markers = _VOCAB_SIZE_TO_MARKERS.get(model_vocab_size)
    if markers is None:
        print(f"  Warning: unexpected model vocab size {model_vocab_size} "
              f"for {model_name}; falling back to all markers.")
        markers = _MARKERS

    tokenizer = get_gpt2_tokenizer_with_markers(markers)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if len(tokenizer) != model_vocab_size:
        raise RuntimeError(
            f"Tokenizer size {len(tokenizer)} != model vocab size {model_vocab_size} "
            f"for {model_name}.  Marker list mapping may be wrong."
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    # No resize — tokenizer and model vocab are already aligned.
    model.to(device).eval()
    n_markers = len(markers)
    print(f"  Loaded {model_name} — vocab {model_vocab_size}, "
          f"{n_markers} marker token(s)")
    return tokenizer, model


# ── chunk helpers (mirrors supervisor's finetune.py) ─────────────────────────

def _split_into_chunks(text: str, tokenizer, max_chunk_size: int, overlap: int = 100) -> list[str]:
    """Split text into overlapping token-level chunks.

    Mirrors supervisor's split_into_chunks().  Returns a list of decoded
    string chunks; if the text is already short enough, returns [text].
    """
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        if end >= len(tokens):
            break
        start = end - overlap
    return chunks


def _merge_chunks(chunks: list[str]) -> str:
    """Join recovered chunks with a single space.

    Mirrors supervisor's merge_chunks().
    """
    if not chunks:
        return ""
    if len(chunks) == 1:
        return chunks[0]
    result = chunks[0]
    for chunk in chunks[1:]:
        result = result.rstrip() + " " + chunk.lstrip()
    return result


def _process_single_chunk(text: str, model, tokenizer) -> str:
    """Recover one short text without batching.

    Mirrors supervisor's process_single_chunk().  Used for texts that are
    individually too long to include in a padded batch, and for each piece
    produced by the chunker.
    """
    max_positions = getattr(model.config, "max_position_embeddings", _GPT2_MAX_POSITIONS)
    prompt = f"Fix this text: {text}\nCorrected:"
    encoding = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = encoding["input_ids"].shape[1]

    if input_len >= max_positions:
        return ""

    text_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    max_new = min(text_tokens + 5, max_positions - input_len - 1)
    min_new = min(max(1, text_tokens - 5), max_new)  # cap so min ≤ max

    if max_new <= 0:
        return ""

    with torch.no_grad():
        out = model.generate(
            **encoding,
            max_new_tokens=max_new,
            min_new_tokens=min_new,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(out[0], skip_special_tokens=True)
    if "Corrected:" in generated:
        return generated.split("Corrected:", 1)[-1].strip()
    return generated.strip()


def _process_long_text(text: str, model, tokenizer) -> str:
    """Recover a text that may be too long for batched generation.

    Mirrors supervisor's process_long_text().  Texts that fit within
    max_input_size are processed in one shot; longer texts are chunked,
    each chunk recovered independently, then merged.
    """
    max_positions = getattr(model.config, "max_position_embeddings", _GPT2_MAX_POSITIONS)
    # Prompt overhead: "Fix this text: \nCorrected:"
    prompt_overhead = len(tokenizer.encode("Fix this text: \nCorrected:", add_special_tokens=False))
    max_input_size = max_positions - prompt_overhead - 50  # ≈ 962 tokens

    token_len = len(tokenizer.encode(text, add_special_tokens=False))
    if token_len <= max_input_size:
        return _process_single_chunk(text, model, tokenizer)

    chunks = _split_into_chunks(text, tokenizer, max_chunk_size=max_input_size, overlap=100)
    recovered_chunks = [_process_single_chunk(chunk, model, tokenizer) for chunk in chunks]
    return _merge_chunks(recovered_chunks)


# ── main entry point ──────────────────────────────────────────────────────────

def recover_batch(model, tokenizer, texts: list[str]) -> list[str]:
    """Recover a batch of perturbed texts.

    Mirrors supervisor's generate_full_samples() strategy:
    1. Separate texts into "short" (fit in a padded batch) vs "long" (need
       chunked single-item processing).
    2. Sort short texts by token length before batching to minimise padding.
    3. Process long texts one at a time via _process_long_text().
    4. Batch short texts with left-padding (already set on the tokenizer).

    Generation settings match supervisor's _batched_generate_predictions():
    - truncation=True (safety net; all short texts are already under the limit)
    - max_new_tokens = max(input_token_lengths) + 5, capped by position budget
    - min_new_tokens = min(input_token_lengths) - 5, clamped to [1, max_new]
    - do_sample=True, temperature=0.3
    """
    max_positions = getattr(model.config, "max_position_embeddings", _GPT2_MAX_POSITIONS)
    prompt_overhead = len(tokenizer.encode("Fix this text: \nCorrected:", add_special_tokens=False))
    max_input_size = max_positions - prompt_overhead - 50  # ≈ 962 tokens

    results: list[str | None] = [None] * len(texts)

    # ── 1. Separate short vs long ────────────────────────────────────────────
    short = []  # (original_idx, text, token_len)
    long  = []  # (original_idx, text)

    for i, text in enumerate(texts):
        token_len = len(tokenizer.encode(text, add_special_tokens=False))
        if token_len <= max_input_size:
            short.append((i, text, token_len))
        else:
            long.append((i, text))

    # ── 2. Process long texts one by one with chunking ───────────────────────
    for i, text in long:
        try:
            results[i] = _process_long_text(text, model, tokenizer)
        except Exception as exc:
            print(f"  Warning: long-text recovery failed ({exc}); returning empty.")
            results[i] = ""

    if torch.cuda.is_available() and long:
        torch.cuda.synchronize()

    # ── 3. Sort short texts by token length (minimises padding) ─────────────
    short.sort(key=lambda x: x[2])

    if short:
        idxs       = [x[0] for x in short]
        batch_texts = [x[1] for x in short]
        prompts    = [f"Fix this text: {t}\nCorrected:" for t in batch_texts]

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
        ).to(device)

        # Guard: flag any input IDs that exceed the model's embedding table.
        model_vocab = model.config.vocab_size
        max_id = int(inputs["input_ids"].max())
        if max_id >= model_vocab:
            bad_ids = inputs["input_ids"][inputs["input_ids"] >= model_vocab].unique().tolist()
            raise RuntimeError(
                f"recover_batch: input contains token IDs {bad_ids} which are >= "
                f"model vocab size {model_vocab}. "
                "Marker tokens in the prompt were not stripped before tokenisation."
            )

        # Use attention_mask sum (= actual token count, ignoring left-padding)
        # to compute the position budget — mirrors supervisor exactly.
        input_len   = int(inputs["attention_mask"].sum(dim=1).max().item())
        text_lengths = [x[2] for x in short]
        max_new = min(max(text_lengths) + 5, max_positions - input_len - 1)
        min_new = min(max(1, min(text_lengths) - 5), max_new)

        if max_new <= 0:
            for idx in idxs:
                results[idx] = ""
        else:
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

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
            for idx, d in zip(idxs, decoded):
                if "Corrected:" in d:
                    tail = d.split("Corrected:", 1)[-1]
                else:
                    tail = d
                results[idx] = tail.strip()

    return results  # type: ignore[return-value]  — all slots filled above


def unload(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()

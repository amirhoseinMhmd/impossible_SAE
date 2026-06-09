import gc
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import get_gpt2_tokenizer_with_markers, MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

device = "cuda" if torch.cuda.is_available() else "cpu"

# GPT-2's maximum context window
_GPT2_MAX_POSITIONS = 1024

# Maps model vocab size → marker tokens added during fine-tuning.
_VOCAB_TO_MARKERS = {
    50257: [],
    50258: [MARKER_REV],
    50259: [MARKER_HOP_SING, MARKER_HOP_PLUR],
}


def load_translation_model(model_name: str):
    """Load a recovery model with a tokenizer matched to its training vocab.
    """
    cfg = AutoConfig.from_pretrained(model_name)
    model_vocab_size = cfg.vocab_size

    markers = _VOCAB_TO_MARKERS.get(model_vocab_size)
    if markers is None:
        raise RuntimeError(
            f"Unexpected vocab size {model_vocab_size} for {model_name}. "
            f"Expected one of {list(_VOCAB_TO_MARKERS)}."
        )

    tokenizer = get_gpt2_tokenizer_with_markers(markers)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.to(device).eval()
    print(f"  Loaded {model_name} — vocab {model_vocab_size}, {len(markers)} marker(s)")
    return tokenizer, model


# chunk helpers 

def _split_into_chunks(text: str, tokenizer, max_chunk_size: int, overlap: int = 100) -> list[str]:
    """Split text into overlapping token-level chunks.Returns a list of decoded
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
    """Join recovered chunks with a single space."""
    if not chunks:
        return ""
    if len(chunks) == 1:
        return chunks[0]
    result = chunks[0]
    for chunk in chunks[1:]:
        result = result.rstrip() + " " + chunk.lstrip()
    return result


def _process_single_chunk(text: str, model, tokenizer) -> str:
    """Recover one short text without batching. Used for texts that are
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

    with torch.inference_mode():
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
    """Recover a text that may be too long for batched generation. Texts that fit within
    max_input_size are processed in one shot; longer texts are chunked,
    each chunk recovered independently, then merged.
    """
    max_positions = getattr(model.config, "max_position_embeddings", _GPT2_MAX_POSITIONS)
    # Prompt overhead: "Fix this text: \nCorrected:"
    prompt_template = "Fix this text: {}\nCorrected:"
    prompt_overhead = len(tokenizer.encode(prompt_template.format("")))
    max_input_size = max_positions - prompt_overhead - 50  # ≈ 962 tokens

    token_len = len(tokenizer.encode(text, add_special_tokens=False))
    if token_len <= max_input_size:
        return _process_single_chunk(text, model, tokenizer)

    chunks = _split_into_chunks(text, tokenizer, max_chunk_size=max_input_size, overlap=100)
    recovered_chunks = [_process_single_chunk(chunk, model, tokenizer) for chunk in chunks]
    return _merge_chunks(recovered_chunks)


# main entry point

def recover_batch(model, tokenizer, texts: list[str]) -> list[str]:
    """Recover a batch of perturbed texts.
    1. Separate texts into "short" vs "long" 
    2. Sort short texts by token length before batching to minimise padding.
    3. Process long texts one at a time via _process_long_text().
    4. Batch short texts with left-padding (already set on the tokenizer).
    """
    max_positions = getattr(model.config, "max_position_embeddings", _GPT2_MAX_POSITIONS)
    prompt_template = "Fix this text: {}\nCorrected:"
    prompt_overhead = len(tokenizer.encode(prompt_template.format("")))
    max_input_size = max_positions - prompt_overhead - 50  # ≈ 962 tokens

    results: list[str | None] = [None] * len(texts)

    # Separate short vs long
    short = []  
    long  = []  

    for i, text in enumerate(texts):
        token_len = len(tokenizer.encode(text, add_special_tokens=False))
        if token_len <= max_input_size:
            short.append((i, text, token_len))
        else:
            long.append((i, text))

    # Process long texts one by one with chunking 
    for i, text in long:
        try:
            results[i] = _process_long_text(text, model, tokenizer)
        except Exception as exc:
            print(f"  Warning: long-text recovery failed ({exc}); returning empty.")
            results[i] = ""

    if torch.cuda.is_available() and long:
        torch.cuda.synchronize()

    # Sort short texts by token length (minimises padding) 
    short.sort(key=lambda x: x[2])

    if short:
        idxs       = [x[0] for x in short]
        batch_texts = [x[1] for x in short]
        prompts    = [f"Fix this text: {t}\nCorrected:" for t in batch_texts]

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_positions,
        ).to(device)

        input_len   = int(inputs["attention_mask"].sum(dim=1).max().item())
        text_lengths = [x[2] for x in short]
        max_new = min(max(text_lengths) + 5, max_positions - input_len - 1)
        min_new = min(max(1, min(text_lengths) - 5), max_new)

        if max_new <= 0:
            for idx in idxs:
                results[idx] = ""
        else:
            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if torch.cuda.is_available()
                else nullcontext()
            )
            with torch.inference_mode():
                with autocast_ctx:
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

    return results  


def unload(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()

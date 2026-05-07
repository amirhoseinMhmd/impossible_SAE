"""
diagnose.py — isolate the CUDA OOB crash that occurs during large runs.

Runs ONLY the recovery model (no BERTScore, spaCy, SAE, PPL) so the GPU
footprint is minimal and the signal is clean.  Logs input/output token IDs
per batch, checks for out-of-bounds IDs, reports GPU memory, and syncs after
every single batch so a device-side assert surfaces at the exact batch.

Usage (from repo root):
    # Reproduce the crash on bnc_spoken-wordHop, skipping to sample 100
    python src/diagnose.py --dataset bnc_spoken --perturbation wordHop --n 1000 --start 100

    # Full run of gutenberg-wordHop to check if that's where it fails
    python src/diagnose.py --dataset gutenberg --perturbation wordHop --n 1000

    # Quick smoke test with small N
    python src/diagnose.py --dataset bnc_spoken --perturbation wordHop --n 20
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import BATCH_SIZE, DATASETS, MODELS
from data_utils import apply_perturbation, load_sentences
from recovery import load_translation_model, unload

# ── args ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Diagnose CUDA OOB in recovery model.")
parser.add_argument("--dataset",      default="bnc_spoken",
                    choices=["gutenberg", "bnc_spoken"])
parser.add_argument("--perturbation", default="wordHop",
                    choices=["partialReverse", "localShuffle", "wordHop"])
parser.add_argument("--n",     type=int, default=1000, help="Total sentences to load")
parser.add_argument("--start", type=int, default=0,   help="Skip the first N sentences")
parser.add_argument("--batch-size", type=int, default=None,
                    help="Override BATCH_SIZE from config (default: use config)")
args = parser.parse_args()

DATASET     = args.dataset
PERTURBATION = args.perturbation
N           = args.n
START       = args.start
BS          = args.batch_size or BATCH_SIZE

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    props = torch.cuda.get_device_properties(0)
    total_mb = props.total_memory / 1024**2
    print(f"GPU: {props.name}  ({total_mb:.0f} MB total VRAM)")

# ── load sentences ───────────────────────────────────────────────────────────
path = DATASETS[DATASET]
sentences = load_sentences(path, N)
print(f"\nLoaded {len(sentences)} sentences from {path}")

# Apply perturbation
impossibles_all = [apply_perturbation(s, PERTURBATION) for s in sentences]
pairs = [(s, imp) for s, imp in zip(sentences, impossibles_all) if imp is not None]
sentences_all, impossibles_all = zip(*pairs) if pairs else ([], [])
sentences_all   = list(sentences_all)
impossibles_all = list(impossibles_all)

# Slice from START
sentences   = sentences_all[START:]
impossibles = impossibles_all[START:]
print(f"After perturbation + None-filter: {len(sentences_all)} pairs")
print(f"Running sentences [{START}:{START+len(sentences)}]  "
      f"({len(sentences)} sentences, {-(-len(sentences)//BS)} batches)")

# ── load model ───────────────────────────────────────────────────────────────
model_name = MODELS[(DATASET, PERTURBATION)]
print(f"\nLoading model: {model_name}")
tokenizer, model = load_translation_model(model_name)
model_vocab = model.config.vocab_size
print(f"Model vocab size (after resize): {model_vocab}")
print(f"Tokenizer vocab size:            {len(tokenizer)}")

# ── run batches ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"Running recovery: {DATASET} / {PERTURBATION}")
print("="*60)

n_errors = 0

for batch_idx, i in enumerate(range(0, len(impossibles), BS)):
    batch_imps  = impossibles[i : i + BS]
    batch_origs = sentences[i : i + BS]
    global_start = START + i
    global_end   = global_start + len(batch_imps)

    # ── GPU memory snapshot ──────────────────────────────────────────────────
    if device == "cuda":
        allocated_mb = torch.cuda.memory_allocated() / 1024**2
        reserved_mb  = torch.cuda.memory_reserved()  / 1024**2
        print(f"\nBatch {batch_idx+1:3d}  [sentences {global_start}–{global_end-1}]  "
              f"GPU alloc={allocated_mb:.0f}MB  reserved={reserved_mb:.0f}MB")
    else:
        print(f"\nBatch {batch_idx+1:3d}  [sentences {global_start}–{global_end-1}]")

    # ── tokenise (no truncation — matches supervisor) ─────────────────────────
    prompts = [f"Fix this text: {t}\nCorrected:" for t in batch_imps]
    inputs  = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=False,
    ).to(device)

    ids = inputs["input_ids"]
    max_id = int(ids.max())
    min_id = int(ids.min())
    print(f"  Input IDs  — min={min_id}  max={max_id}  shape={list(ids.shape)}")

    if max_id >= model_vocab:
        bad = ids[ids >= model_vocab].unique().tolist()
        print(f"  *** OOB INPUT IDs DETECTED: {bad} (vocab={model_vocab}) ***")
        n_errors += 1

    # ── generate (supervisor settings) ───────────────────────────────────────
    input_len   = ids.shape[1]
    max_positions = getattr(model.config, "max_position_embeddings", 1024)

    if input_len >= max_positions:
        print(f"  *** BATCH TOO LONG ({input_len} tokens >= {max_positions}) — skipping ***")
        n_errors += 1
        continue

    text_lengths = [len(tokenizer.encode(t)) for t in batch_imps]
    max_new = min(max(text_lengths) + 5, max_positions - input_len - 1)
    min_new = max(1, min(text_lengths) - 5)
    max_new = max(max_new, min_new)

    try:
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

        # Sync immediately — surfaces any device-side assert at this line
        if device == "cuda":
            torch.cuda.synchronize()

        # ── check output IDs ─────────────────────────────────────────────────
        out_max = int(out.max())
        out_min = int(out.min())
        print(f"  Output IDs — min={out_min}  max={out_max}  shape={list(out.shape)}")

        if out_max >= model_vocab:
            bad_out = out[out >= model_vocab].unique().tolist()
            print(f"  *** OOB OUTPUT IDs DETECTED: {bad_out} (vocab={model_vocab}) ***")
            n_errors += 1

        # ── decode (skip_special_tokens=True matches supervisor) ─────────────
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        for j, (orig, imp, dec) in enumerate(zip(batch_origs, batch_imps, decoded)):
            tail = dec.split("Corrected:", 1)[-1].strip() if "Corrected:" in dec else dec.strip()
            if not tail:
                print(f"  [sentence {global_start+j}] WARNING: empty recovery output")
                print(f"    orig: {orig[:80]!r}")
                print(f"    imp:  {imp[:80]!r}")

    except RuntimeError as e:
        print(f"\n*** RuntimeError on batch {batch_idx+1} (sentences {global_start}–{global_end-1}) ***")
        print(f"  {e}")
        if device == "cuda":
            try:
                torch.cuda.synchronize()
            except RuntimeError as sync_err:
                print(f"  CUDA synchronize also failed: {sync_err}")
        n_errors += 1
        # Continue to next batch to find all failing batches
        continue

print("\n" + "="*60)
print(f"Done. Errors / warnings detected: {n_errors}")
if n_errors == 0:
    print("No OOB token IDs or CUDA errors detected in this range.")
    print("Try a different --start offset or --dataset/--perturbation.")
print("="*60)

unload(model)

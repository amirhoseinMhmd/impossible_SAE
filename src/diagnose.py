"""
diagnose.py — traces the GPU perplexity / tokenizer crash that occurred in full runs.

Checks, in order:
  1. Whether slow vs fast GPT-2 tokenizer produce valid IDs for marker characters.
  2. Whether ppl_model.forward() survives marker-containing texts on the active device.
  3. Whether the CUDA context stays healthy after perplexity calls (i.e. no silent poison).
  4. A mini stress-test: 20 marker-containing sentences, reports any bad IDs or exceptions.

Run from the repo root:
    python src/diagnose.py
"""

import sys
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR
from utils.reverse import partial_reverse
from utils.shuffle import local_shuffle
from utils.hop import wordhop

MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]
device = "cuda" if torch.cuda.is_available() else "cpu"

SAMPLE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore.",
    "How much wood would a woodchuck chuck.",
    "To be or not to be that is the question.",
    "All that glitters is not gold.",
    "It was the best of times it was the worst of times.",
    "Call me Ishmael some years ago never mind how long precisely.",
    "It is a truth universally acknowledged.",
    "In the beginning God created the heavens and the earth.",
    "We hold these truths to be self-evident.",
    "Four score and seven years ago our fathers brought forth.",
    "The only thing we have to fear is fear itself.",
    "Ask not what your country can do for you.",
    "I have a dream that one day this nation will rise up.",
    "That's one small step for man one giant leap for mankind.",
    "Never in the field of human conflict was so much owed.",
    "We shall fight on the beaches we shall fight on the landing grounds.",
    "The truth is rarely pure and never simple.",
    "To lose one parent may be regarded as a misfortune.",
    "I am no bird and no net ensnares me.",
]


def sep(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ── 1. Tokenizer ID range check ──────────────────────────────
sep("1. TOKENIZER ID RANGE FOR MARKER CHARACTERS")

slow = GPT2Tokenizer.from_pretrained("gpt2")
fast = GPT2TokenizerFast.from_pretrained("gpt2")
vocab_size = 50257

print(f"Device: {device}  |  GPT-2 vocab size: {vocab_size}\n")
print(f"{'Marker':<20} {'Slow IDs':<40} {'Fast IDs':<40} {'Slow OK':<10} {'Fast OK'}")
print("-" * 120)

slow_all_ok = True
fast_all_ok = True
for m in MARKERS:
    s_ids = slow.encode(m, add_special_tokens=False)
    f_ids = fast.encode(m, add_special_tokens=False)
    s_ok = all(0 <= i < vocab_size for i in s_ids)
    f_ok = all(0 <= i < vocab_size for i in f_ids)
    slow_all_ok &= s_ok
    fast_all_ok &= f_ok
    # Use unicode escape so the output is safe on any terminal encoding
    m_safe = m.encode("unicode_escape").decode("ascii")
    print(f"{m_safe:<20} {str(s_ids):<40} {str(f_ids):<40} {'OK' if s_ok else 'OOB':<10} {'OK' if f_ok else 'OOB'}")

print(f"\nSummary -> slow tokenizer: {'ALL OK' if slow_all_ok else 'HAS OOB IDs'}  |  "
      f"fast tokenizer: {'ALL OK' if fast_all_ok else 'HAS OOB IDs'}")


# ── 2. Perplexity on a marker-containing sentence ────────────
sep("2. PPL FORWARD PASS WITH MARKER TEXT (slow tokenizer)")

ppl_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

def compute_ppl(text, tokenizer, label=""):
    ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    max_id = ids.max().item()
    oob = (ids >= vocab_size).sum().item()
    print(f"  [{label}] tokens={ids.shape[1]}  max_id={max_id}  oob={oob}", end="  ")
    if oob > 0:
        print("⚠ OOB — clamping")
        ids = ids.clamp(0, vocab_size - 1)
    try:
        with torch.no_grad():
            loss = ppl_model(ids, labels=ids).loss
        ppl = torch.exp(loss).item()
        # Explicit sync to catch async CUDA errors immediately
        if device == "cuda":
            torch.cuda.synchronize()
        print(f"ppl={ppl:.2f}  OK")
        return ppl, True
    except Exception as e:
        print(f"EXCEPTION: {e}")
        return float("nan"), False


test_text_rev  = partial_reverse("The quick brown fox jumps over the lazy dog.")
test_text_shuf = local_shuffle("She sells seashells by the seashore.", window_size=3, seed=42)
test_text_hop  = wordhop("How much wood would a woodchuck chuck.")

for txt, label in [
    (test_text_rev,  "partialReverse"),
    (test_text_shuf, "localShuffle"),
    (test_text_hop,  "wordHop"),
]:
    if txt is None:
        print(f"  [{label}] skipped (None output)")
        continue
    print(f"  Input: {txt[:80].encode('unicode_escape').decode('ascii')}")
    compute_ppl(txt, slow, label + "/slow")
    compute_ppl(txt, fast, label + "/fast")
    print()


# ── 3. CUDA context health after error ───────────────────────
sep("3. CUDA CONTEXT HEALTH CHECK")

if device != "cuda":
    print("  Skipped — not running on CUDA.")
else:
    print("  Injecting a deliberately OOB token ID to trigger CUDA assert...")
    # Build a tensor with a known-bad ID
    bad_ids = torch.tensor([[vocab_size + 5]], dtype=torch.long, device=device)
    survived = True
    try:
        with torch.no_grad():
            ppl_model(bad_ids, labels=bad_ids).loss.item()
        torch.cuda.synchronize()
        print("  No error fired (unexpected — OOB was not caught).")
    except Exception as e:
        print(f"  Exception caught: {type(e).__name__}: {str(e)[:200]}")

    # Now check if subsequent valid operations still work
    print("  Testing a clean forward pass after the error...")
    clean_ids = slow("Hello world.", return_tensors="pt").input_ids.to(device)
    try:
        with torch.no_grad():
            loss = ppl_model(clean_ids, labels=clean_ids).loss
        torch.cuda.synchronize()
        print(f"  Clean pass succeeded (ppl={torch.exp(loss).item():.2f}).  CUDA context: HEALTHY")
    except Exception as e:
        print(f"  Clean pass FAILED: {e}")
        print("  CUDA context: POISONED ✗ — this is the root cause of cascading failures in long runs.")
        survived = False

    if not survived:
        print("\n  → Fix: never let OOB IDs reach the model. The slow tokenizer + clamping must both be in place.")


# ── 4. Stress test: 20 sentences × 3 perturbations ──────────
sep("4. STRESS TEST: 20 sentences × 3 perturbations (slow tokenizer)")

perturbations = {
    "partialReverse": partial_reverse,
    "localShuffle":   lambda t: local_shuffle(t, window_size=3, seed=42),
    "wordHop":        wordhop,
}

n_ok = 0
n_fail = 0
n_skip = 0
max_id_seen = 0

for sentence in SAMPLE_SENTENCES:
    for pert_name, pert_fn in perturbations.items():
        imp = pert_fn(sentence)
        if imp is None:
            n_skip += 1
            continue
        ids = slow(imp, return_tensors="pt").input_ids
        mid = ids.max().item()
        max_id_seen = max(max_id_seen, mid)
        oob = (ids >= vocab_size).sum().item()
        if oob > 0:
            print(f"  OOB  {pert_name}: {imp[:60].encode('unicode_escape').decode('ascii')}  ids max={mid}")
            n_fail += 1
        else:
            n_ok += 1

print(f"\n  Sentences: {len(SAMPLE_SENTENCES)}  ×  perturbations: {len(perturbations)}")
print(f"  Skipped (None output): {n_skip}")
print(f"  OK (valid IDs):        {n_ok}")
print(f"  OOB failures:          {n_fail}")
print(f"  Max token ID seen:     {max_id_seen}  (limit: {vocab_size - 1})")

if n_fail == 0:
    print("\n  Slow tokenizer: CLEAN on all samples")
else:
    print(f"\n  ✗ {n_fail} samples had OOB IDs — clamping is load-bearing, not just a safety net.")

print("\nDiagnosis complete.")

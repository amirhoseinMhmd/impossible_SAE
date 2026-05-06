"""
diagnose.py  --  Traces the bnc_spoken CUDA crash from the full pipeline run.

Error observed on cluster:
    CUDA assert in vectorized_gather_kernel (ind >= ind_dim_size)
    at extract_features(orig, ...) for the bnc_spoken condition.

Background:
    CUDA kernel asserts are ASYNCHRONOUS. The bad embedding lookup fires
    silently, and the error only surfaces at the NEXT .to(device) call --
    which happened to be inside HookedTransformer.to_tokens(). This means
    the actual culprit is an earlier CUDA operation, not to_tokens() itself.

    Timeline for bnc_spoken/partialReverse:
      1. recover_batch()        <- GPU: recovery model (vocab resized to 50260)
      2. compute_bertscore()    <- GPU: BERT model
      3. loop: extract_features(orig, ...) <- .to(device) triggers async error

    Candidates for the bad operation: (1) or (2).

This script tests:
  1. Character-set differences between bnc_spoken and gutenberg.
  2. Whether slow vs fast GPT-2 tokenizer produces OOB IDs on any text.
  3. Whether the recovery tokenizer (GPT-2 + 3 marker special tokens,
     vocab=50260) produces IDs that are OOB for the PPL model (vocab=50257).
  4. Whether observer.to_tokens() itself produces OOB IDs.

ON THE CLUSTER, also run with CUDA_LAUNCH_BLOCKING=1:
    CUDA_LAUNCH_BLOCKING=1 python src/diagnose.py --n 1000
  This makes CUDA errors synchronous so the traceback points at the exact
  bad line rather than the next arbitrary .to(device) call.

Run from the repo root:
    python src/diagnose.py [--n N]  (default N=50)
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import GPT2Tokenizer, GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR
from utils.reverse import partial_reverse
from utils.shuffle import local_shuffle
from utils.hop import wordhop

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=50, help="Sentences per dataset to test")
args = parser.parse_args()
N = args.n

VOCAB_SIZE = 50257
PERTURBATIONS = {
    "partialReverse": partial_reverse,
    "localShuffle":   lambda t: local_shuffle(t, window_size=3, seed=42),
    "wordHop":        wordhop,
}

slow_tok = GPT2Tokenizer.from_pretrained("gpt2")
fast_tok = GPT2TokenizerFast.from_pretrained("gpt2")


def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def load(path, n):
    with open(path, encoding="utf-8") as f:
        lines = [l.strip().strip('"') for l in f if l.strip()]
    return lines[:n]


def check_ids(text, tokenizer, label):
    """Return (max_id, n_oob, ids_list)."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    oob = [i for i in ids if not (0 <= i < VOCAB_SIZE)]
    return max(ids) if ids else -1, len(oob), ids


# ── Load data ────────────────────────────────────────────────
gutenberg  = load("data/1k_gutenberg.test",  N)
bnc_spoken = load("data/1k_bnc_spoken.test", N)
print(f"Loaded {len(gutenberg)} gutenberg and {len(bnc_spoken)} bnc_spoken sentences (N={N})")


# ── 1. Character-set comparison ──────────────────────────────
sep("1. CHARACTER SET: bnc_spoken vs gutenberg")

gut_chars = set("".join(gutenberg))
bnc_chars = set("".join(bnc_spoken))
only_bnc  = bnc_chars - gut_chars
only_gut  = gut_chars - bnc_chars

print(f"  Unique chars in gutenberg:   {len(gut_chars)}")
print(f"  Unique chars in bnc_spoken:  {len(bnc_chars)}")
def char_repr(c):
    return f"U+{ord(c):04X}" + (f" ({c})" if ord(c) < 128 else "")

print(f"  Only in bnc_spoken ({len(only_bnc)}):  "
      + ", ".join(char_repr(c) for c in sorted(only_bnc)[:30]))
print(f"  Only in gutenberg  ({len(only_gut)}):  "
      + ", ".join(char_repr(c) for c in sorted(only_gut)[:30]))

# Any non-ASCII?
bnc_non_ascii = [(i, s) for i, s in enumerate(bnc_spoken) if any(ord(c) > 127 for c in s)]
gut_non_ascii = [(i, s) for i, s in enumerate(gutenberg)  if any(ord(c) > 127 for c in s)]
print(f"\n  bnc_spoken non-ASCII sentences: {len(bnc_non_ascii)}")
for idx, s in bnc_non_ascii[:5]:
    chars = [c for c in s if ord(c) > 127]
    print(f"    [{idx}] {s[:80].encode('unicode_escape').decode('ascii')}  "
          f"  non-ASCII: {[c.encode('unicode_escape').decode('ascii') for c in chars]}")
print(f"  gutenberg  non-ASCII sentences: {len(gut_non_ascii)}")
for idx, s in gut_non_ascii[:5]:
    chars = [c for c in s if ord(c) > 127]
    print(f"    [{idx}] {s[:80].encode('unicode_escape').decode('ascii')}  "
          f"  non-ASCII: {[c.encode('unicode_escape').decode('ascii') for c in chars]}")


# ── 2. Tokenizer OOB check: original sentences ───────────────
sep("2. OOB IDs IN ORIGINAL SENTENCES (slow vs fast tokenizer)")

def scan_sentences(sentences, label):
    slow_oob, fast_oob = [], []
    slow_max = fast_max = 0
    for i, s in enumerate(sentences):
        s_max, s_n, _  = check_ids(s, slow_tok, "slow")
        f_max, f_n, _  = check_ids(s, fast_tok, "fast")
        slow_max = max(slow_max, s_max)
        fast_max = max(fast_max, f_max)
        if s_n > 0:
            slow_oob.append((i, s, s_n, s_max))
        if f_n > 0:
            fast_oob.append((i, s, f_n, f_max))
    print(f"\n  {label} ({len(sentences)} sentences)")
    print(f"    slow: max_id={slow_max}  OOB sentences={len(slow_oob)}")
    print(f"    fast: max_id={fast_max}  OOB sentences={len(fast_oob)}")
    for i, s, n, mx in fast_oob[:5]:
        print(f"      [fast OOB] idx={i}  n_oob={n}  max_id={mx}  "
              f"text={s[:60].encode('unicode_escape').decode('ascii')}")
    return slow_oob, fast_oob

gut_s_oob, gut_f_oob = scan_sentences(gutenberg,  "gutenberg")
bnc_s_oob, bnc_f_oob = scan_sentences(bnc_spoken, "bnc_spoken")


# ── 3. Tokenizer OOB check: perturbed sentences ──────────────
sep("3. OOB IDs IN PERTURBED SENTENCES (the ppl_imp_kept culprit)")

print("  Testing fast tokenizer on impossible texts (old code path)...\n")

fast_oob_total = {}
slow_oob_total = {}

for ds_name, sentences in [("gutenberg", gutenberg), ("bnc_spoken", bnc_spoken)]:
    for pert_name, pert_fn in PERTURBATIONS.items():
        fast_hits, slow_hits = [], []
        for i, s in enumerate(sentences):
            imp = pert_fn(s)
            if imp is None:
                continue
            _, f_n, f_ids = check_ids(imp, fast_tok, "fast")
            _, s_n, s_ids = check_ids(imp, slow_tok, "slow")
            if f_n > 0:
                fast_hits.append((i, s, imp, f_ids))
            if s_n > 0:
                slow_hits.append((i, s, imp, s_ids))
        key = f"{ds_name}/{pert_name}"
        fast_oob_total[key] = len(fast_hits)
        slow_oob_total[key] = len(slow_hits)
        status = "PROBLEM" if fast_hits else "OK"
        print(f"  {key:<35}  fast OOB={len(fast_hits):3d}  slow OOB={len(slow_hits):3d}  [{status}]")
        for i, orig, imp, ids in fast_hits[:3]:
            oob_ids = [x for x in ids if x >= VOCAB_SIZE]
            print(f"      orig: {orig[:50].encode('unicode_escape').decode('ascii')}")
            print(f"      imp:  {imp[:70].encode('unicode_escape').decode('ascii')}")
            print(f"      OOB token IDs: {oob_ids}")


# ── 3b. Recovery tokenizer: IDs that are OOB for the PPL model ──
sep("3b. RECOVERY TOKENIZER OOB FOR PPL MODEL (vocab=50257)")

print("  The recovery tokenizer adds markers as special tokens (IDs 50257-50259).")
print("  NOTE: in the live pipeline, perplexity uses ppl_tokenizer (GPT2Tokenizer),")
print("  not the recovery tokenizer -- so these IDs never reach the PPL model.")
print("  This check is purely diagnostic: it shows what WOULD happen if they did,")
print("  and confirms markers always produce OOB IDs when treated as special tokens.\n")

from utils.utils import get_gpt2_tokenizer_with_markers
MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]
rec_tok = get_gpt2_tokenizer_with_markers(MARKERS)
rec_vocab = len(rec_tok)  # 50260
ppl_vocab = 50257

print(f"  Recovery tokenizer vocab size: {rec_vocab}")
print(f"  PPL model vocab size:          {ppl_vocab}")
print(f"  Marker token IDs in rec_tok:   {[rec_tok.convert_tokens_to_ids(m) for m in MARKERS]}\n")

for ds_name, sentences in [("gutenberg", gutenberg), ("bnc_spoken", bnc_spoken)]:
    for pert_name, pert_fn in PERTURBATIONS.items():
        hits = []
        for i, s in enumerate(sentences):
            imp = pert_fn(s)
            if imp is None:
                continue
            ids = rec_tok.encode(imp, add_special_tokens=False)
            oob_for_ppl = [x for x in ids if x >= ppl_vocab]
            if oob_for_ppl:
                hits.append((i, s, imp, oob_for_ppl))
        key = f"{ds_name}/{pert_name}"
        status = "markers=OOB (expected; not the live code path)" if hits else "no markers"
        print(f"  {key:<35}  hits={len(hits):3d}  [{status}]")
        for i, orig, imp, oob in hits[:3]:
            print(f"      orig: {orig[:50].encode('unicode_escape').decode('ascii')}")
            print(f"      imp:  {imp[:70].encode('unicode_escape').decode('ascii')}")
            print(f"      OOB IDs (markers): {oob}")


# ── 4. observer.to_tokens() OOB check (CPU safe) ────────────
sep("4. observer.to_tokens() OOB CHECK (TransformerLens, CPU)")

print("  Loading GPT-2 observer on CPU...")
from transformer_lens import HookedTransformer
observer = HookedTransformer.from_pretrained("gpt2", device="cpu")
observer_vocab = observer.cfg.d_vocab
print(f"  Observer vocab size: {observer_vocab}")

tl_oob = {}
for ds_name, sentences in [("gutenberg", gutenberg), ("bnc_spoken", bnc_spoken)]:
    hits = []
    for i, s in enumerate(sentences):
        token_ids = observer.to_tokens(s, prepend_bos=True)[0].tolist()
        oob = [x for x in token_ids if x >= observer_vocab]
        if oob:
            hits.append((i, s, oob))
    tl_oob[ds_name] = hits
    print(f"\n  {ds_name}: {len(hits)} sentences with OOB IDs from to_tokens()")
    for i, s, oob in hits[:5]:
        print(f"    [{i}] OOB IDs: {oob}  text: {s[:60].encode('unicode_escape').decode('ascii')}")

# Also test perturbed texts
print("\n  Testing perturbed texts through observer.to_tokens()...")
for ds_name, sentences in [("gutenberg", gutenberg), ("bnc_spoken", bnc_spoken)]:
    for pert_name, pert_fn in PERTURBATIONS.items():
        hits = []
        for i, s in enumerate(sentences):
            imp = pert_fn(s)
            if imp is None:
                continue
            token_ids = observer.to_tokens(imp, prepend_bos=True)[0].tolist()
            oob = [x for x in token_ids if x >= observer_vocab]
            if oob:
                hits.append((i, s, imp, oob))
        key = f"{ds_name}/{pert_name}"
        print(f"  {key:<35}  OOB hits={len(hits)}")
        for i, orig, imp, oob in hits[:3]:
            print(f"      imp:  {imp[:60].encode('unicode_escape').decode('ascii')}")
            print(f"      OOB IDs: {oob}")


# ── 5. Summary ───────────────────────────────────────────────
sep("5. SUMMARY")

any_fast_oob = any(v > 0 for v in fast_oob_total.values())
any_slow_oob = any(v > 0 for v in slow_oob_total.values())
any_tl_oob   = any(len(v) > 0 for v in tl_oob.values())

print(f"  Fast tokenizer produces OOB IDs on perturbed text: {'YES (root cause)' if any_fast_oob else 'No'}")
print(f"  Slow tokenizer produces OOB IDs on perturbed text: {'YES' if any_slow_oob else 'No'}")
print(f"  observer.to_tokens() produces OOB IDs: {'YES (direct cause)' if any_tl_oob else 'No'}")

if any_fast_oob and not any_slow_oob:
    print("\n  CONCLUSION: GPT2TokenizerFast produces OOB IDs for marker characters in")
    print("  perturbed text. This poisons the CUDA context during ppl_imp_kept computation.")
    print("  The error surfaces asynchronously at the next .to(device) call (to_tokens).")
    print("  FIX: use GPT2Tokenizer (slow) for perplexity -- already applied in pipeline.py.")
elif any_tl_oob:
    print("\n  CONCLUSION: observer.to_tokens() itself produces OOB IDs for some sentences.")
    print("  This is a direct (not async) crash. Add ID clamping before observer.run_with_cache().")
elif not any_fast_oob and not any_slow_oob and not any_tl_oob:
    print("\n  No OOB IDs reproduced locally. The bug is cluster-specific.")
    print("  Most likely cause: GPT2TokenizerFast behaves differently on that system's")
    print("  tokenizers build (e.g. different Rust version or unicode normalization).")
    print("\n  Next step on the cluster:")
    print("    CUDA_LAUNCH_BLOCKING=1 python src/diagnose.py --n 1000")
    print("  This makes CUDA errors synchronous so the traceback shows the EXACT bad line.")
    print("  The slow tokenizer + clamping fix in pipeline.py/metrics.py should prevent")
    print("  the crash; CUDA_LAUNCH_BLOCKING=1 will confirm whether it does.")

print("\nDiagnosis complete.")

"""
verify_metrics.py — check that our metric implementations match the supervisor's.

Runs both implementations on identical inputs and flags any discrepancies.

Usage (from repo root):
    python src/verify_metrics.py
"""

import sys
import math
from pathlib import Path

import numpy as np
import spacy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_bleu, compute_exact_match, compute_dep_metrics_docs, _adl, _triples
from src.data_utils import load_sentences

# ── reference implementations (copied verbatim from supervisor's code) ────────

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def supervisor_bleu(prediction: list, actual: list):
    smoothing = SmoothingFunction().method1
    scores = []
    for pred, act in zip(prediction, actual):
        pred_tokens = pred.split()
        act_tokens  = act.split()
        score = sentence_bleu([act_tokens], pred_tokens, smoothing_function=smoothing)
        scores.append(score)
    return sum(scores) / len(scores)


def supervisor_exact_match(prediction: list, actual: list):
    matches = sum(pred == act for pred, act in zip(prediction, actual))
    return matches / len(prediction)


def supervisor_get_dep_triples(doc):
    triples = set()
    for token in doc:
        if token.dep_ != "ROOT":
            triples.add((token.text.lower(), token.dep_, token.head.text.lower()))
    return triples


def supervisor_compare_dependencies(actual_doc, prediction_doc):
    actual_triples = supervisor_get_dep_triples(actual_doc)
    pred_triples   = supervisor_get_dep_triples(prediction_doc)
    if not actual_triples or not pred_triples:
        return {"precision": 0, "recall": 0, "f1": 0}
    matched   = actual_triples & pred_triples
    precision = len(matched) / len(pred_triples)
    recall    = len(matched) / len(actual_triples)
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def supervisor_avg_dep_length(doc):
    lengths = [abs(t.i - t.head.i) for t in doc if t.dep_ != "ROOT"]
    return np.mean(lengths) if lengths else 0.0


def supervisor_load_sentences(path, n):
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and len(line.split()) >= 3:
                sentences.append(line)
    return sentences[:n]


# ── test data ─────────────────────────────────────────────────────────────────

PAIRS = [
    # (reference/original, prediction/recovered)
    ("The cat sat on the mat", "The cat is on the mat"),
    ("Hello world this is a test", "Hello world this is a test"),
    ("She quickly walked to the store", "She walked quickly toward the store"),
    ("John gave Mary the book yesterday", "John gave the book to Mary"),
    ("The dog chased the ball across the yard", "The dog ran after the ball"),
]

ORIGINALS   = [p[0] for p in PAIRS]
PREDICTIONS = [p[1] for p in PAIRS]


def check_close(name, ours, theirs, tol=1e-6):
    if isinstance(ours, float) and isinstance(theirs, float):
        if math.isnan(ours) and math.isnan(theirs):
            print(f"  {name}: both NaN — OK")
            return True
        ok = abs(ours - theirs) < tol
        status = "✅" if ok else "❌"
        print(f"  {status} {name}: ours={ours:.6f}  supervisor={theirs:.6f}  diff={abs(ours-theirs):.2e}")
        return ok
    else:
        ok = ours == theirs
        status = "✅" if ok else "❌"
        print(f"  {status} {name}: ours={ours!r}  supervisor={theirs!r}")
        return ok


# ── 1. BLEU ───────────────────────────────────────────────────────────────────
print("=" * 60)
print("1. BLEU")
print("=" * 60)
all_ok = True
for orig, pred in PAIRS:
    ours  = compute_bleu(orig, pred)
    theirs = supervisor_bleu([pred], [orig])
    ok = check_close(f"bleu({orig[:30]!r})", ours, theirs)
    all_ok = all_ok and ok
print(f"  Overall: {'✅ PASS' if all_ok else '❌ FAIL'}\n")


# ── 2. Exact match ────────────────────────────────────────────────────────────
print("=" * 60)
print("2. EXACT MATCH")
print("=" * 60)
all_ok = True
for orig, pred in PAIRS:
    ours   = compute_exact_match(orig, pred)
    theirs = supervisor_exact_match([pred], [orig])
    ok = check_close(f"em({orig[:30]!r})", ours, theirs)
    all_ok = all_ok and ok
print(f"  Overall: {'✅ PASS' if all_ok else '❌ FAIL'}\n")


# ── 3. Dependency metrics ─────────────────────────────────────────────────────
print("=" * 60)
print("3. DEPENDENCY TRIPLES F1 + ADL")
print("=" * 60)
print("Loading spaCy en_core_web_trf...")
try:
    nlp = spacy.load("en_core_web_trf")
except OSError:
    nlp = spacy.load("en_core_web_sm")
    print("  (fell back to en_core_web_sm)")

all_ok = True
for orig, pred in PAIRS:
    o_doc = nlp(orig)
    p_doc = nlp(pred)

    # F1
    ours_f1   = compute_dep_metrics_docs(o_doc, p_doc)["dep_f1"]
    theirs_f1 = supervisor_compare_dependencies(o_doc, p_doc)["f1"]
    ok1 = check_close(f"dep_f1({orig[:30]!r})", ours_f1, theirs_f1)

    # ADL (original)
    ours_adl   = _adl(o_doc)
    theirs_adl = supervisor_avg_dep_length(o_doc)
    ok2 = check_close(f"adl_orig({orig[:30]!r})", ours_adl, theirs_adl)

    # Triple sets identical?
    ours_triples   = _triples(o_doc)
    theirs_triples = supervisor_get_dep_triples(o_doc)
    ok3 = ours_triples == theirs_triples
    print(f"  {'✅' if ok3 else '❌'} triples identical: {ok3}")

    all_ok = all_ok and ok1 and ok2 and ok3
print(f"  Overall: {'✅ PASS' if all_ok else '❌ FAIL'}\n")


# ── 4. Sentence loading filter ────────────────────────────────────────────────
print("=" * 60)
print("4. SENTENCE LOADING (min 3-token filter)")
print("=" * 60)
all_ok = True
for path in ["data/1k_gutenberg.test", "data/1k_bnc_spoken.test"]:
    p = Path(path)
    if not p.exists():
        print(f"  SKIP: {path} not found")
        continue
    ours   = load_sentences(path, n=10_000)
    theirs = supervisor_load_sentences(path, n=10_000)
    ok = ours == theirs
    status = "✅" if ok else "❌"
    print(f"  {status} {path}: ours={len(ours)}  supervisor={len(theirs)}")
    if not ok:
        # Find first difference
        for i, (o, t) in enumerate(zip(ours, theirs)):
            if o != t:
                print(f"    First diff at index {i}:")
                print(f"      ours:       {o!r}")
                print(f"      supervisor: {t!r}")
                break
        if len(ours) != len(theirs):
            print(f"    Count differs: ours {len(ours)} vs supervisor {len(theirs)}")
    all_ok = all_ok and ok
print(f"  Overall: {'✅ PASS' if all_ok else '❌ FAIL'}\n")


# ── 5. Summary ────────────────────────────────────────────────────────────────
print("=" * 60)
print("5. KNOWN INTENTIONAL DIFFERENCES (not bugs)")
print("=" * 60)
print("""
  dep_f1_imp (impossible vs original):
    Supervisor uses token-remapping (compute_perturbed_baseline_f1) — does NOT
    parse the scrambled text with spaCy, instead remaps original arcs to new
    positions and checks if relative order is preserved.
    We parse the scrambled text directly with spaCy and compute triple F1.
    → Our dep_f1_imp values will differ from the supervisor's input_vs_actual F1.
    → dep_f1_rec (recovery vs original) is computed identically. ✅

  Perplexity tokenizer:
    Supervisor uses GPT2TokenizerFast (Rust-based).
    We use GPT2Tokenizer (slow, Python) to avoid marker-token OOB issues.
    → Should produce identical token IDs for standard text; minor edge-case diffs.

  BERTScore:
    We add this; supervisor did not include it. Not a discrepancy.
""")

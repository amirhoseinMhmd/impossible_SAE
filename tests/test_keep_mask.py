"""Regression test for the pooling mask (src/keep_mask.py).

Runs against the real perturbed strings in results/N999_mean/surface.csv:
  1. every marker occurrence is masked (exactly three byte-fragment tokens per marker),
  2. nothing but BOS is masked in texts without markers,
  3. BOS is always masked and ordinary tokens are kept.

Run with:  python tests/test_keep_mask.py        (or: pytest tests/test_keep_mask.py)
Needs only transformers, pandas and torch (no TransformerLens / SAELens).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from keep_mask import _tokenizer, build_keep_mask, MARKERS

SURFACE = ROOT / "results" / "N999_mean" / "surface.csv"
FRAGMENTS_PER_MARKER = 3


def ids_with_bos(text):
    return [_tokenizer.bos_token_id] + _tokenizer.encode(text, add_special_tokens=False)


def n_markers(text):
    return sum(text.count(m) for m in MARKERS)


def masked_non_bos(text):
    keep = build_keep_mask(ids_with_bos(text))
    return int((~keep[1:]).sum())


def test_plain_text_keeps_everything_but_bos():
    ids = ids_with_bos("The teacher explains the lesson to her students.")
    keep = build_keep_mask(ids)
    assert not keep[0] and bool(keep[1:].all())


def test_markers_after_space_and_bare_are_masked():
    for m in MARKERS:
        for text in (f"a good {m} sentence .", f"{m} a good sentence ."):
            assert masked_non_bos(text) == FRAGMENTS_PER_MARKER, (m, text)


def test_all_marker_occurrences_masked_in_real_perturbed_strings():
    df = pd.read_csv(SURFACE, usecols=["impossible"])
    texts = [t for t in df["impossible"].astype(str) if n_markers(t)]
    assert len(texts) > 1000, "expected the marker perturbations in surface.csv"
    bad = [t for t in texts if masked_non_bos(t) != FRAGMENTS_PER_MARKER * n_markers(t)]
    assert not bad, f"{len(bad)}/{len(texts)} marker sentences not masked exactly, e.g. {bad[0][:80]!r}"


def test_no_false_positives_in_texts_without_markers():
    df = pd.read_csv(SURFACE, usecols=["original", "impossible", "recovered"])
    for col in df.columns:
        texts = [t for t in df[col].astype(str) if not n_markers(t)]
        bad = [t for t in texts if masked_non_bos(t) != 0]
        assert not bad, f"{col}: {len(bad)}/{len(texts)} marker-free texts lose tokens, e.g. {bad[0][:80]!r}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")

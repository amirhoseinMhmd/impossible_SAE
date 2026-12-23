"""Which token positions enter the sentence-level pooling of SAE activations.

Position 0 (BOS) is always excluded. Perturbation markers are excluded as well: they are
artificial insertions that appear only in the Perturbed text.

Markers are single characters outside the GPT-2 vocabulary, so they are tokenized into byte
fragments (three tokens each), and the first fragment depends on the preceding character:
a marker alone is (8582, 227, 223), but after a space, as in every perturbed sentence, it is
(12520, 227, 223). An earlier version searched only for the bare form and therefore masked
almost none of the markers in the real inputs (PartialReverse 2-11% of sentences, WordHop 0%).
We now search for both forms.

This module imports only `transformers`, so it can be tested without TransformerLens.
"""
import sys
from pathlib import Path

import torch
from transformers import GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

MARKERS = (MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR)


def marker_sequences(tokenizer, markers=MARKERS):
    """All token-id sequences a marker can take: bare, and after a space."""
    seqs = set()
    for m in markers:
        for variant in (m, " " + m):
            seqs.add(tuple(tokenizer.encode(variant, add_special_tokens=False)))
    return sorted(seqs)


# Standard GPT-2 tokenizer (the observer's tokenizer)
_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
_MARKER_SEQS = marker_sequences(_tokenizer)


def build_keep_mask(token_ids: list[int], marker_seqs=None) -> torch.BoolTensor:
    """Boolean tensor (True = include in pooling) for a token sequence.

    Position 0 (BOS) and every position covered by a marker sequence are excluded."""
    seqs = _MARKER_SEQS if marker_seqs is None else marker_seqs
    keep = [True] * len(token_ids)
    keep[0] = False  # BOS
    for seq in seqs:
        n = len(seq)
        seq_l = list(seq)
        for i in range(len(token_ids) - n + 1):
            if token_ids[i:i + n] == seq_l:
                for j in range(n):
                    keep[i + j] = False
    return torch.tensor(keep, dtype=torch.bool)


# name used throughout the code base
_build_keep_mask = build_keep_mask

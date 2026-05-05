import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2TokenizerFast
from transformer_lens import HookedTransformer
from sae_lens import SAE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

from config import OBSERVER_MODEL, SAE_RELEASE, SAE_HOOK, POOLING

device = "cuda" if torch.cuda.is_available() else "cpu"

# Standard GPT-2 tokenizer — same vocab as HookedTransformer uses internally.
# Markers are not special tokens here; they tokenize as byte-level fragments.
_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

# Pre-compute the byte-level token ID sequences for each marker so we can
# find and mask those positions after tokenisation.
_MARKER_SEQS = [
    tuple(_tokenizer.encode(m, add_special_tokens=False))
    for m in [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]
]


def _build_keep_mask(token_ids: list[int]) -> torch.BoolTensor:
    """Return a boolean tensor (True = include in pooling) for a token sequence."""
    keep = [True] * len(token_ids)
    for seq in _MARKER_SEQS:
        n = len(seq)
        seq_l = list(seq)
        for i in range(len(token_ids) - n + 1):
            if token_ids[i : i + n] == seq_l:
                for j in range(n):
                    keep[i + j] = False
    return torch.tensor(keep, dtype=torch.bool)


def load_observer_and_sae():
    observer = HookedTransformer.from_pretrained(OBSERVER_MODEL).to(device)
    observer.eval()
    result = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_HOOK)
    sae = result[0] if isinstance(result, tuple) else result
    sae = sae.to(device)
    return observer, sae


def pool_features(activations: torch.Tensor, strategy: str, keep_mask: torch.BoolTensor) -> np.ndarray:
    """
    Pool token-level SAE activations to a sentence vector, skipping marker positions.

    activations : (1, n_tokens, n_features)
    strategy    : "mean" | "max" | "sum"
    keep_mask   : (n_tokens,) bool — True means include this position

    Returns np.ndarray of shape (n_features,).
    """
    acts = activations.squeeze(0)                   # (n_tokens, n_features)
    mask = keep_mask.to(acts.device)
    kept = acts[mask]                               # (n_keep, n_features)

    if kept.shape[0] == 0:                          # safety: all positions were markers
        kept = acts

    if strategy == "mean":
        return kept.mean(dim=0).cpu().numpy()
    elif strategy == "max":
        return kept.max(dim=0).values.cpu().numpy()
    elif strategy == "sum":
        return kept.sum(dim=0).cpu().numpy()
    else:
        raise ValueError(f"Unknown pooling strategy: {strategy!r}")


def extract_features(text: str, observer, sae) -> np.ndarray | None:
    """Extract a pooled SAE feature vector for one sentence. Returns None if text is empty."""
    if not text.strip():
        return None

    tokens = observer.to_tokens(text)               # (1, n_tokens), BOS at position 0
    token_ids = tokens[0].tolist()
    keep_mask = _build_keep_mask(token_ids)         # BOS won't match any marker sequence

    with torch.no_grad():
        _, cache = observer.run_with_cache(tokens, names_filter=[SAE_HOOK])
        activations = sae.encode(cache[SAE_HOOK])   # (1, n_tokens, n_features)

    return pool_features(activations, POOLING, keep_mask)

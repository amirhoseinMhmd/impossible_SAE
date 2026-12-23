import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2TokenizerFast
from transformer_lens import HookedTransformer
from sae_lens import SAE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

from config import OBSERVER_MODEL, SAE_RELEASE, POOLING

device = "cuda" if torch.cuda.is_available() else "cpu"

# Token-position mask and marker sequences live in keep_mask.py (testable without TransformerLens)
from keep_mask import _tokenizer, _MARKER_SEQS, _build_keep_mask  # noqa: F401


def hook_for_layer(layer: int) -> str:
    """Return the TransformerLens hook name for a given GPT-2 layer."""
    return f"blocks.{layer}.hook_resid_pre"


def load_observer() -> HookedTransformer:
    """Load the GPT-2 observer model. Shared across all layers."""
    observer = HookedTransformer.from_pretrained(OBSERVER_MODEL).to(device)
    observer.eval()
    return observer


def load_sae(layer: int) -> SAE:
    """Load the SAE for a specific layer."""
    hook = hook_for_layer(layer)
    result = SAE.from_pretrained(release=SAE_RELEASE, sae_id=hook)
    sae = result[0] if isinstance(result, tuple) else result
    return sae.to(device)


def pool_features(activations: torch.Tensor, strategy: str, keep_mask: torch.BoolTensor) -> np.ndarray:
    """
    Pool token-level SAE activations to a sentence vector, skipping marker positions.
    Returns np.ndarray of shape (n_features,).
    """
    acts = activations.squeeze(0)           # (n_tokens, n_features)
    mask = keep_mask.to(acts.device)
    kept = acts[mask]                       # (n_keep, n_features)

    if kept.shape[0] == 0:                  # safety: all positions were markers
        kept = acts

    if strategy == "mean":
        return kept.mean(dim=0).cpu().numpy()
    elif strategy == "max":
        return kept.max(dim=0).values.cpu().numpy()
    elif strategy == "sum":
        return kept.sum(dim=0).cpu().numpy()
    else:
        raise ValueError(f"Unknown pooling strategy: {strategy!r}")


def extract_features(text: str, observer: HookedTransformer, sae: SAE, hook: str) -> np.ndarray | None:
    """Extract a pooled SAE feature vector for one sentence.
    Returns None if text is empty.
    """
    if not text.strip():
        return None

    tokens = observer.to_tokens(text)       # (1, n_tokens), BOS at position 0
    token_ids = tokens[0].tolist()
    keep_mask = _build_keep_mask(token_ids)
    with torch.no_grad():
        _, cache = observer.run_with_cache(tokens, names_filter=[hook])
        activations = sae.encode(cache[hook])   # (1, n_tokens, n_features)

    return pool_features(activations, POOLING, keep_mask)

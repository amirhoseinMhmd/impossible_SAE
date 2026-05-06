import re
import sys
from pathlib import Path

import numpy as np
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

_MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]
_smoothing = SmoothingFunction().method1

device = "cuda" if torch.cuda.is_available() else "cpu"


def _strip_markers(text: str) -> str:
    for m in _MARKERS:
        text = text.replace(m, "")
    return re.sub(r"\s+", " ", text).strip()


def _adl(doc) -> float:
    lengths = [abs(t.i - t.head.i) for t in doc if t.dep_ != "ROOT"]
    return float(np.mean(lengths)) if lengths else 0.0


def _triples(doc) -> set:
    return {(t.text.lower(), t.dep_, t.head.text.lower())
            for t in doc if t.dep_ != "ROOT"}


def compute_dep_metrics_docs(orig_doc, pred_doc) -> dict:
    """Return ADL and dep-triple F1 from pre-parsed spaCy docs.

    Use this in the pipeline after batch-parsing with nlp.pipe() so that
    en_core_web_trf runs in batch mode rather than one sentence at a time.
    """
    g, p = _triples(orig_doc), _triples(pred_doc)
    if not g or not p:
        dep_f1 = 0.0
    else:
        m = len(g & p)
        pr = m / len(p)
        rc = m / len(g)
        dep_f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0

    return {
        "adl_orig": _adl(orig_doc),
        "adl_pred": _adl(pred_doc),
        "dep_f1":   dep_f1,
    }


def compute_dep_metrics(orig_text: str, pred_text: str, nlp) -> dict:
    """Parse both texts and return ADL and dep-triple F1.

    Convenience wrapper for single-sentence use (e.g. analysis scripts).
    For the pipeline, prefer compute_dep_metrics_docs() with nlp.pipe() batching.
    """
    return compute_dep_metrics_docs(nlp(orig_text), nlp(pred_text))


def compute_bleu(reference: str, prediction: str) -> float:
    if not prediction.strip():
        return 0.0
    return sentence_bleu(
        [reference.split()], prediction.split(), smoothing_function=_smoothing
    )


def compute_exact_match(reference: str, prediction: str) -> float:
    return float(reference == prediction)


def compute_bertscore(references: list[str], candidates: list[str], scorer) -> list[float]:
    """Return per-pair BERTScore F1. Empty candidates get 0.0 without hitting the scorer."""
    non_empty = [(i, r, c) for i, (r, c) in enumerate(zip(references, candidates)) if c is not None and c.strip()]
    results = [0.0] * len(candidates)
    if non_empty:
        idxs, refs, cands = zip(*non_empty)
        _, _, F1 = scorer.score(list(cands), list(refs))
        for i, score in zip(idxs, F1.tolist()):
            results[i] = score
    return results


def compute_perplexity(text: str, ppl_model, ppl_tokenizer, strip_markers: bool = True) -> float:
    if strip_markers:
        text = _strip_markers(text)
    if not text.strip():
        return float("nan")
    try:
        ids = ppl_tokenizer(text, return_tensors="pt").input_ids.to(device)
        if ids.size(1) < 2:
            return float("nan")
        # Safety net: clamp token IDs to the valid vocabulary range.
        # The pipeline uses GPT2Tokenizer (slow) which should always produce valid IDs,
        # but guard here in case a different tokenizer is passed in.
        oob = (ids >= ppl_model.config.vocab_size).sum().item()
        if oob > 0:
            print(f"  Warning: {oob} out-of-bounds token IDs detected — slow tokenizer may not be fixing the root cause")
        ids = ids.clamp(0, ppl_model.config.vocab_size - 1)
        with torch.no_grad():
            loss = ppl_model(ids, labels=ids).loss
        return torch.exp(loss).item()
    except Exception as e:
        print(f"  Warning: perplexity computation failed ({e})")
        return float("nan")

import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
from bert_score import BERTScorer
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from tqdm.auto import tqdm

_src  = Path(__file__).resolve().parent
_root = _src.parent
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_root))

from config import (
    BATCH_SIZE, DATASETS, MODELS, N_SAMPLES, PERTURBATIONS,
    POOLING, RESULTS_DIR,
)
# ── data helpers (formerly data_utils.py) ────────────────────────────────────

from utils.shuffle import local_shuffle, full_shuffle
from utils.reverse import partial_reverse
from utils.hop import wordhop

def load_sentences(path, n=N_SAMPLES):
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and len(line.split()) >= 3:
                sentences.append(line)
    return sentences[:n]

def apply_perturbation(text, mode):
    if mode == "localShuffle":
        return local_shuffle(text, window_size=3)
    if mode == "partialReverse":
        return partial_reverse(text)
    if mode == "wordHop":
        return wordhop(text)
    if mode == "fullShuffle":
        return full_shuffle(text, seed=57)
    raise ValueError(f"Unknown perturbation mode: {mode!r}")

def wordhop_passthrough_rate(originals, impossibles):
    """Fraction of wordHop outputs that are identical to the original (diagnostic only)."""
    unchanged = sum(1 for o, i in zip(originals, impossibles) if o == i)
    return unchanged / len(originals) if originals else 0.0

# ─────────────────────────────────────────────────────────────────────────────
from metrics import (
    compute_bertscore, compute_bleu, compute_exact_match,
    compute_perplexity, compute_dep_metrics_docs,
)
from recovery import load_translation_model, recover_batch, unload
from sae_features import extract_features, hook_for_layer, load_observer, load_sae

device = "cuda" if torch.cuda.is_available() else "cpu"

def run_dir() -> Path:
    return Path(RESULTS_DIR)

def surface_path() -> Path:
    return run_dir() / "surface.csv"

def features_dir() -> Path:
    return run_dir() / "features"

def features_path(layer: int) -> Path:
    return features_dir() / f"L{layer}.npz"

def analysis_dir(layer: int) -> Path:
    return run_dir() / "analysis" / f"L{layer}"


# Phase 1: surface pipeline

def _run_surface_condition(
    dataset_name, perturbation,
    bert_scorer, ppl_model, ppl_tokenizer, nlp,
) -> list[dict]:
    """Run one (dataset, perturbation) condition without SAE features.

    Returns a list of row dicts containing texts and all surface metrics.
    """
    path = DATASETS[dataset_name]
    sentences = load_sentences(path, N_SAMPLES)
    impossibles = [apply_perturbation(s, perturbation) for s in sentences]

    passthrough = wordhop_passthrough_rate(sentences, impossibles)
    if perturbation == "wordHop":
        print(f"  wordHop passthrough rate: {passthrough:.1%}")

    # partial_reverse returns None for sentences with <3 tokens.
    pairs = [(s, imp) for s, imp in zip(sentences, impossibles) if imp is not None]
    if len(pairs) < len(sentences):
        print(f"  dropped {len(sentences) - len(pairs)} sentences with None perturbation output")
    sentences, impossibles = zip(*pairs) if pairs else ([], [])
    sentences, impossibles = list(sentences), list(impossibles)

    # Recovery
    model_name = MODELS[(dataset_name, perturbation)]
    tokenizer, model = load_translation_model(model_name)
    recovered = []
    for i in tqdm(range(0, len(impossibles), BATCH_SIZE),
                  desc=f"{dataset_name}-{perturbation}"):
        batch = impossibles[i : i + BATCH_SIZE]
        recovered.extend(recover_batch(model, tokenizer, batch))
    # Get better errors if cuda fails
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    unload(model)

    # Batch BERTScore
    bert_rec = compute_bertscore(sentences, recovered, bert_scorer)
    bert_imp = compute_bertscore(sentences, impossibles, bert_scorer)
    # Synchronise after BERTScore GPU work for the same reason
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Batch spaCy parsing
    docs_orig = list(nlp.pipe(sentences))
    docs_imp  = list(nlp.pipe(impossibles))
    docs_rec  = list(nlp.pipe(recovered))

    rows = []
    n_dropped_empty = 0
    for orig, imp, rec, d_o, d_i, d_r, b_rec, b_imp in zip(
        sentences, impossibles, recovered,
        docs_orig, docs_imp, docs_rec,
        bert_rec, bert_imp,
    ):
        if not rec.strip():
            n_dropped_empty += 1
            continue

        dep_rec = compute_dep_metrics_docs(d_o, d_r)
        dep_imp = compute_dep_metrics_docs(d_o, d_i)

        rows.append({
            "dataset":      dataset_name,
            "perturbation": perturbation,
            "original":     orig,
            "impossible":   imp,
            "recovered":    rec,

            "adl_orig":     dep_rec["adl_orig"],
            "adl_imp":      dep_imp["adl_pred"],
            "adl_rec":      dep_rec["adl_pred"],

            "em_rec":       compute_exact_match(orig, rec),
            "em_imp":       compute_exact_match(orig, imp),

            "bleu_rec":     compute_bleu(orig, rec),
            "bleu_imp":     compute_bleu(orig, imp),

            "dep_f1_rec":   dep_rec["dep_f1"],
            "dep_f1_imp":   dep_imp["dep_f1"],

            "bert_f1_rec":  b_rec,
            "bert_f1_imp":  b_imp,

            "ppl_orig":         compute_perplexity(orig, ppl_model, ppl_tokenizer),
            "ppl_imp_stripped": compute_perplexity(imp,  ppl_model, ppl_tokenizer, strip_markers=True),
            "ppl_imp_kept":     compute_perplexity(imp,  ppl_model, ppl_tokenizer, strip_markers=False),
            "ppl_rec":          compute_perplexity(rec,  ppl_model, ppl_tokenizer),
        })

    print(f"  dropped: {n_dropped_empty} empty recovery ({len(rows)} rows kept)")
    return rows


def run_surface_pipeline(perturbations=None) -> pd.DataFrame:
    """Phase 1: run all conditions, save surface CSV. Returns the DataFrame.

    Args:
        perturbations: Optional list of perturbation names to run (e.g. ["fullShuffle"]).
                       Defaults to all perturbations in config.PERTURBATIONS.
    """
    active_perturbations = perturbations if perturbations is not None else PERTURBATIONS

    os.makedirs(run_dir(), exist_ok=True)
    out = surface_path()

    # Load any already-completed conditions
    if out.exists():
        df_existing = pd.read_csv(out)
        done = set(zip(df_existing["dataset"], df_existing["perturbation"]))
        print(f"Found existing surface file with {len(df_existing)} rows.")
        print(f"  Completed conditions: {done}")
    else:
        df_existing = pd.DataFrame()
        done = set()

    all_conditions = [(ds, pt) for ds in DATASETS for pt in active_perturbations]
    todo = [(ds, pt) for ds, pt in all_conditions if (ds, pt) not in done]

    if not todo:
        print(f"All surface conditions already complete. Loading from {out}")
        return df_existing

    print("=== Phase 1: surface pipeline ===")
    print(f"  {len(done)} condition(s) already done, {len(todo)} remaining.")
    print("Loading shared models (BERTScorer, GPT-2 PPL, spaCy)...")

    bert_scorer = BERTScorer(
        lang="en", model_type="bert-base-uncased",
        device=device, rescale_with_baseline=True,
    )
    ppl_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    ppl_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    nlp = spacy.load("en_core_web_trf")

    all_rows = list(df_existing.to_dict("records"))

    for dataset_name, perturbation in todo:
        print(f"\n[{dataset_name} / {perturbation}]")
        rows = _run_surface_condition(
            dataset_name, perturbation,
            bert_scorer, ppl_model, ppl_tokenizer, nlp,
        )
        all_rows.extend(rows)
        # Checkpoint: save after every condition
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f"  Checkpoint saved ({len(all_rows)} rows total -> {out})")

    df = pd.DataFrame(all_rows)
    print(f"\nPhase 1 complete — {len(df)} rows saved to {out}")
    return df


# Phase 2: per-layer feature extraction

def run_features_for_layer(layer: int, df_surface: pd.DataFrame, observer) -> None:
    """Phase 2: extract SAE features for one layer and save npz.

    Args:
        layer:      SAE layer index (0–11 for GPT-2 small).
        df_surface: DataFrame produced by run_surface_pipeline().
        observer:   Shared HookedTransformer, loaded once by the caller.
    """
    os.makedirs(features_dir(), exist_ok=True)
    out = features_path(layer)
    hook = hook_for_layer(layer)
    print(f"\n=== Phase 2: layer {layer} ({hook}) ===")

    if out.exists():
        print(f"  Features already exist at {out}, skipping.")
        return

    print(f"  Loading SAE for layer {layer}...")
    sae = load_sae(layer)

    feats_orig, feats_imp, feats_rec = [], [], []
    n_dropped = 0

    for _, row in tqdm(df_surface.iterrows(), total=len(df_surface),
                       desc=f"L{layer} features"):
        f_o = extract_features(row["original"],   observer, sae, hook)
        f_i = extract_features(row["impossible"], observer, sae, hook)
        f_r = extract_features(row["recovered"],  observer, sae, hook)

        if f_o is None or f_i is None or f_r is None:
            # Should not happen since surface pipeline filters empty texts, but just in case            n_dropped += 1
            continue

        feats_orig.append(f_o)
        feats_imp.append(f_i)
        feats_rec.append(f_r)

    if n_dropped:
        print(f"  Warning: dropped {n_dropped} rows with None features (unexpected).")

    np.savez_compressed(
        out,
        orig=np.array(feats_orig),
        imp=np.array(feats_imp),
        rec=np.array(feats_rec),
    )
    print(f"  Saved {len(feats_orig)} feature vectors to {out}")

    # Free SAE memory before the next layer
    del sae
    gc.collect()
    torch.cuda.empty_cache()


# Combined entry point 

def run_all(layers: list[int], perturbations=None) -> None:
    """Run phase 1 then phase 2 for each requested layer.

    Args:
        layers:       List of SAE layer indices to extract features for.
        perturbations: Optional list of perturbation names to restrict to.
                       Defaults to all perturbations in config.PERTURBATIONS.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Phase 1 (skips automatically if surface CSV already exists)
    df_surface = run_surface_pipeline(perturbations=perturbations)

    # Phase 2 (filter surface rows to the requested perturbations, then extract)
    if perturbations is not None:
        df_features = df_surface[df_surface["perturbation"].isin(perturbations)].reset_index(drop=True)
        print(f"  Filtered to perturbation(s) {perturbations}: {len(df_features)} rows (of {len(df_surface)} total)")
    else:
        df_features = df_surface

    print(f"\n=== Phase 2: extracting features for layers {layers} ===")
    print("Loading observer (GPT-2)...")
    observer = load_observer()

    for layer in layers:
        run_features_for_layer(layer, df_features, observer)

    print(f"\nDone. Results in {run_dir()}/")

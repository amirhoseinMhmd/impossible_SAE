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
    BATCH_SIZE, DATASETS, N_SAMPLES, PERTURBATIONS, recovery_model,
    POOLING, RESULTS_DIR,
)
from utils.shuffle import local_shuffle, full_shuffle
from utils.reverse import partial_reverse
from utils.hop import wordhop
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


# Phase 1 - surface

def _run_surface_condition(dataset_name, perturbation,
                           bert_scorer, ppl_model, ppl_tokenizer, nlp):
    path = DATASETS[dataset_name]
    sentences = load_sentences(path, N_SAMPLES)
    impossibles = [apply_perturbation(s, perturbation) for s in sentences]

    if perturbation == "wordHop":
        pt = sum(1 for o, i in zip(sentences, impossibles) if o == i)
        print(f"  wordHop passthrough: {pt}/{len(sentences)} ({pt/len(sentences):.1%})")

    pairs = [(s, imp) for s, imp in zip(sentences, impossibles) if imp is not None]
    if len(pairs) < len(sentences):
        print(f"  dropped {len(sentences) - len(pairs)} sentences (None perturbation output)")
    sentences, impossibles = zip(*pairs) if pairs else ([], [])
    sentences, impossibles = list(sentences), list(impossibles)

    model_name = recovery_model(dataset_name, perturbation)
    tokenizer, model = load_translation_model(model_name)
    recovered = []
    for i in tqdm(range(0, len(impossibles), BATCH_SIZE),
                  desc=f"{dataset_name}-{perturbation}"):
        recovered.extend(recover_batch(model, tokenizer, impossibles[i : i + BATCH_SIZE]))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    unload(model)

    bert_rec = compute_bertscore(sentences, recovered, bert_scorer)
    bert_imp = compute_bertscore(sentences, impossibles, bert_scorer)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    docs_orig = list(nlp.pipe(sentences))
    docs_imp  = list(nlp.pipe(impossibles))
    docs_rec  = list(nlp.pipe(recovered))

    rows = []
    n_dropped = 0
    for orig, imp, rec, d_o, d_i, d_r, b_rec, b_imp in zip(
        sentences, impossibles, recovered,
        docs_orig, docs_imp, docs_rec,
        bert_rec, bert_imp,
    ):
        if not rec.strip():
            n_dropped += 1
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

    print(f"  dropped {n_dropped} empty recoveries ({len(rows)} rows kept)")
    return rows


def run_surface_pipeline(perturbations=None) -> pd.DataFrame:
    active = perturbations if perturbations is not None else PERTURBATIONS

    os.makedirs(run_dir(), exist_ok=True)
    out = surface_path()

    if out.exists():
        df_existing = pd.read_csv(out)
        done = set(zip(df_existing["dataset"], df_existing["perturbation"]))
        print(f"Existing surface file: {len(df_existing)} rows, {len(done)} conditions done.")
    else:
        df_existing = pd.DataFrame()
        done = set()

    todo = [(ds, pt) for ds in DATASETS for pt in active if (ds, pt) not in done]
    if not todo:
        print(f"All surface conditions complete. Loading from {out}")
        return df_existing

    print(f"=== Phase 1: surface pipeline — {len(todo)} condition(s) remaining ===")
    print("Loading shared models (BERTScorer, GPT-2 PPL, spaCy)...")
    bert_scorer = BERTScorer(lang="en", model_type="bert-base-uncased",
                             device=device, rescale_with_baseline=True)
    ppl_model   = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    ppl_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    nlp = spacy.load("en_core_web_trf")

    all_rows = list(df_existing.to_dict("records"))
    for dataset_name, perturbation in todo:
        print(f"\n[{dataset_name} / {perturbation}]")
        all_rows.extend(_run_surface_condition(
            dataset_name, perturbation, bert_scorer, ppl_model, ppl_tokenizer, nlp))
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f"  Checkpoint: {len(all_rows)} rows -> {out}")

    df = pd.DataFrame(all_rows)
    print(f"\nPhase 1 complete — {len(df)} rows saved to {out}")
    return df


# Phase 2 - SAE features

def run_features_for_layer(layer: int, df_surface: pd.DataFrame, observer) -> None:
    os.makedirs(features_dir(), exist_ok=True)
    out  = features_path(layer)
    hook = hook_for_layer(layer)
    print(f"\n=== Phase 2: layer {layer} ({hook}) ===")

    if out.exists():
        print(f"  Already exists at {out}, skipping.")
        return

    print(f"  Loading SAE for layer {layer}...")
    sae = load_sae(layer)

    feats_orig, feats_imp, feats_rec = [], [], []
    n_dropped = 0
    for _, row in tqdm(df_surface.iterrows(), total=len(df_surface), desc=f"L{layer}"):
        f_o = extract_features(row["original"],   observer, sae, hook)
        f_i = extract_features(row["impossible"], observer, sae, hook)
        f_r = extract_features(row["recovered"],  observer, sae, hook)
        if f_o is None or f_i is None or f_r is None:
            n_dropped += 1
            continue
        feats_orig.append(f_o)
        feats_imp.append(f_i)
        feats_rec.append(f_r)

    if n_dropped:
        print(f"  Warning: {n_dropped} rows with None features dropped.")

    np.savez_compressed(out,
        orig=np.array(feats_orig), imp=np.array(feats_imp), rec=np.array(feats_rec))
    print(f"  Saved {len(feats_orig)} feature vectors to {out}")

    del sae
    gc.collect()
    torch.cuda.empty_cache()


# Entry point to run all

def run_all(layers: list[int], perturbations=None) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_surface = run_surface_pipeline(perturbations=perturbations)

    if perturbations is not None:
        df_features = df_surface[df_surface["perturbation"].isin(perturbations)].reset_index(drop=True)
        print(f"  Filtered to {perturbations}: {len(df_features)} rows")
    else:
        df_features = df_surface

    print(f"\n=== Phase 2: extracting features for layers {layers} ===")
    print("Loading observer (GPT-2)...")
    observer = load_observer()
    for layer in layers:
        run_features_for_layer(layer, df_features, observer)
    print(f"\nDone. Results in {run_dir()}/")

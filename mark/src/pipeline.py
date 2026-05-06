import os
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
from bert_score import BERTScorer
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from tqdm.auto import tqdm

from config import (
    BATCH_SIZE, DATASETS, MODELS, N_SAMPLES, PERTURBATIONS,
    RESULTS_DIR, RUN_TAG,
)
from data_utils import apply_perturbation, load_sentences, wordhop_passthrough_rate
from metrics import compute_bertscore, compute_bleu, compute_exact_match, compute_perplexity, compute_dep_metrics_docs
from recovery import load_translation_model, recover_batch, unload
from sae_features import extract_features, load_observer_and_sae

device = "cuda" if torch.cuda.is_available() else "cpu"


def run_condition(dataset_name, perturbation, observer, sae, bert_scorer, ppl_model, ppl_tokenizer, nlp):
    """Run one (dataset, perturbation) condition. Returns a list of row dicts."""
    path = DATASETS[dataset_name]
    sentences = load_sentences(path, N_SAMPLES)
    impossibles = [apply_perturbation(s, perturbation) for s in sentences]

    passthrough = wordhop_passthrough_rate(sentences, impossibles)
    if perturbation == "wordHop":
        print(f"  wordHop passthrough rate: {passthrough:.1%}")

    # partial_reverse returns None for sentences with <3 tokens (e.g. short BNC utterances).
    # Filter those out before any downstream processing.
    pairs = [(s, imp) for s, imp in zip(sentences, impossibles) if imp is not None]
    if len(pairs) < len(sentences):
        print(f"  dropped {len(sentences) - len(pairs)} sentences with None perturbation output")
    sentences, impossibles = zip(*pairs) if pairs else ([], [])
    sentences, impossibles = list(sentences), list(impossibles)

    # Recovery — load and unload translation model per condition
    model_name = MODELS[(dataset_name, perturbation)]
    tokenizer, model = load_translation_model(model_name)

    recovered = []
    for i in tqdm(range(0, len(impossibles), BATCH_SIZE),
                  desc=f"{dataset_name}-{perturbation}"):
        batch = impossibles[i : i + BATCH_SIZE]
        recovered.extend(recover_batch(model, tokenizer, batch))

    unload(model)

    # Batch BERTScore
    bert_rec = compute_bertscore(sentences, recovered, bert_scorer)
    bert_imp = compute_bertscore(sentences, impossibles, bert_scorer)

    # Batch spaCy parsing — run nlp.pipe() once per text list so en_core_web_trf
    # processes sentences in batch rather than one at a time.
    # docs_imp is parsed from raw impossible text including marker tokens (🅂/🄿/🅁).
    # Markers appear as nodes in the dependency tree, which may distort ADL for the
    # impossible condition. This matches the notebook and supervisor's implementation.
    docs_orig = list(nlp.pipe(sentences))
    docs_imp  = list(nlp.pipe(impossibles))
    docs_rec  = list(nlp.pipe(recovered))

    rows = []
    n_dropped_empty = 0
    n_dropped_sae   = 0

    for orig, imp, rec, d_o, d_i, d_r, b_rec, b_imp in zip(
        sentences, impossibles, recovered, docs_orig, docs_imp, docs_rec, bert_rec, bert_imp
    ):
        if not rec.strip():
            n_dropped_empty += 1
            continue

        f_o = extract_features(orig, observer, sae)
        f_i = extract_features(imp,  observer, sae)
        f_r = extract_features(rec,  observer, sae)
        if f_o is None or f_i is None or f_r is None:
            n_dropped_sae += 1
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

            # Perplexity: orig and rec have no markers — compute once.
            # Impossible text: compute twice per supervisor requirement.
            "ppl_orig":         compute_perplexity(orig, ppl_model, ppl_tokenizer),
            "ppl_imp_stripped": compute_perplexity(imp,  ppl_model, ppl_tokenizer, strip_markers=True),
            "ppl_imp_kept":     compute_perplexity(imp,  ppl_model, ppl_tokenizer, strip_markers=False),
            "ppl_rec":          compute_perplexity(rec,  ppl_model, ppl_tokenizer),

            "feat_orig": f_o,
            "feat_imp":  f_i,
            "feat_rec":  f_r,
        })

    print(f"  dropped: {n_dropped_empty} empty recovery, {n_dropped_sae} None SAE features "
          f"({len(rows)} rows kept)")
    return rows


def run_all_conditions():
    """Load shared models once, loop over all conditions, save output."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading shared models...")
    observer, sae = load_observer_and_sae()

    bert_scorer = BERTScorer(
        lang="en", model_type="bert-base-uncased",
        device=device, rescale_with_baseline=True,
    )

    ppl_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    # Use the slow tokenizer (GPT2Tokenizer, not GPT2TokenizerFast) so that marker
    # unicode characters (🅁, 🅂, 🄿) are always tokenized via the byte-to-unicode
    # mapping and produce valid IDs. The fast tokenizer has edge cases on some systems
    # that produce out-of-bounds IDs, crashing the CUDA embedding kernel.
    ppl_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    nlp = spacy.load("en_core_web_trf")

    all_rows = []
    for dataset_name in DATASETS:
        for perturbation in PERTURBATIONS:
            print(f"\n[{dataset_name} / {perturbation}]")
            rows = run_condition(
                dataset_name, perturbation,
                observer, sae, bert_scorer, ppl_model, ppl_tokenizer, nlp,
            )
            all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    print(f"\nTotal rows collected: {len(df)}")

    # Save features separately
    np.savez_compressed(
        Path(RESULTS_DIR) / f"sae_features_{N_SAMPLES}_{RUN_TAG}.npz",
        orig=df["feat_orig"].tolist(),
        imp=df["feat_imp"].tolist(),
        rec=df["feat_rec"].tolist(),
    )

    # Save metrics (drop feature columns)
    df_metrics = df.drop(columns=["feat_orig", "feat_imp", "feat_rec"])
    out_stem = Path(RESULTS_DIR) / f"results_metrics_{N_SAMPLES}_{RUN_TAG}"
    df_metrics.to_csv(str(out_stem) + ".csv", index=False)
    df_metrics.to_pickle(str(out_stem) + ".pkl")

    print(f"Saved to {RESULTS_DIR}/ with tag {RUN_TAG}")

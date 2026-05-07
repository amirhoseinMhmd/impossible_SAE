# Impossible Projects — SAE Feature Recovery Pipeline

This project investigates whether sparse autoencoder (SAE) features in GPT-2
are recoverable after deliberate syntactic perturbations. Sentences are
corrupted (reversed, shuffled, or word-hopped), passed through a fine-tuned
recovery model, and the resulting SAE feature vectors are compared to the
originals.

---

## Project structure

```
Impossible_projects/
├── src/               Source code
│   ├── config.py      Central configuration (N_SAMPLES, layers, datasets, …)
│   ├── run.py         Entry point — run the pipeline from the command line
│   ├── pipeline.py    Two-phase pipeline logic (surface + feature extraction)
│   ├── sae_features.py  Observer model, SAE loading, feature extraction
│   ├── data_utils.py  Dataset loading and perturbation helpers
│   ├── metrics.py     Surface metrics: BLEU, BERTScore, dep F1, perplexity
│   ├── recovery.py    Translation-model loading and batch recovery
│   ├── analysis.py    Post-hoc analysis and plots for a single layer
│   └── diagnose.py    Diagnostic script for tokenizer / CUDA OOB issues
├── utils/             Shared perturbation utilities (used by src/)
│   ├── utils.py       Marker constants, tokenizer helpers
│   ├── reverse.py     partial_reverse perturbation
│   ├── shuffle.py     local_shuffle perturbation
│   └── hop.py         wordhop perturbation
├── data/              Test sentence files (1k sentences each)
│   ├── 1k_gutenberg.test
│   └── 1k_bnc_spoken.test
└── results/           Pipeline output (gitignored large files)
    ├── surface_{N}.csv                     Phase 1 output — shared across layers
    ├── sae_features_{N}_L{layer}_{pool}.npz  Phase 2 output — one per layer
    └── feature_set_metrics_…csv            Analysis output
```

---

## How the pipeline works

The pipeline is split into two phases so that the expensive surface work
(recovery, BERTScore, perplexity, dependency parsing) is only done once,
and SAE feature extraction can be added or re-run for individual layers
without repeating phase 1.

### Phase 1 — surface pipeline

For each `(dataset, perturbation)` condition:

1. Load sentences from `data/`.
2. Apply the perturbation (`partialReverse`, `localShuffle`, or `wordHop`)
   to produce *impossible* texts with marker tokens (`🅁`, `🅂`, `🄿`).
3. Run the fine-tuned HuggingFace recovery model (`the-amirhosein/…`) to
   produce *recovered* texts.
4. Compute surface metrics for each sentence triple (orig / imp / rec):
   - **BLEU** and **exact match**
   - **BERTScore F1** (bert-base-uncased, rescaled)
   - **Dependency F1** and **average dependency length (ADL)** via spaCy
     (`en_core_web_trf`)
   - **Perplexity** under GPT-2 (slow tokenizer; computed with and without
     markers stripped for the impossible condition)

Output: `results/surface_{N_SAMPLES}.csv`

This file is read by phase 2 and by `analysis.py`. If it already exists,
phase 1 is skipped automatically.

### Phase 2 — SAE feature extraction (per layer)

For each requested SAE layer:

1. Load the GPT-2 observer (`transformer_lens.HookedTransformer`) — shared
   across all layers.
2. Load the SAE for this layer from `sae_lens` (`gpt2-small-res-jb`,
   hook `blocks.{layer}.hook_resid_pre`).
3. For every row in `surface_{N_SAMPLES}.csv`, run the observer on
   `original`, `impossible`, and `recovered` text and encode the residual
   stream activations through the SAE.
4. Pool token-level feature vectors to a single sentence vector (mean / max
   / sum, set in `config.py`).
5. Save the three feature matrices to
   `results/sae_features_{N_SAMPLES}_L{layer}_{POOLING}.npz`.

Marker token positions are masked out before pooling so they do not distort
the feature vectors.

---

## Running the pipeline

All commands are run from the **repo root**.

### Full run (surface + all layers in `config.SAE_LAYERS`)

```bash
python src/run.py
```

### Specific layers only

```bash
python src/run.py --layers 6          # single layer
python src/run.py --layers 3,6,9      # comma-separated
python src/run.py --layers all        # all 12 layers (1-12)
```

### Run phases separately

Useful on a cluster where you want to run phase 1 on a CPU node and
phase 2 on a GPU node, or add new layers later without re-running recovery.

```bash
# Phase 1 only (no GPU needed for SAE extraction, but BERTScore benefits from one)
python src/run.py --phase surface

# Phase 2 only — surface CSV must already exist
python src/run.py --phase features --layers 6
python src/run.py --phase features --layers all
```

### Analysis (single layer)

```bash
python src/analysis.py --layer 6
python src/analysis.py --layer 6 --n 1000 --pooling mean
```

Full argument list:

| Argument | Default | Description |
|---|---|---|
| `--layer` | 6 | SAE layer to analyse |
| `--n` | 1000 | `N_SAMPLES` used when running the pipeline |
| `--pooling` | mean | Pooling strategy (`mean` / `max` / `sum`) |
| `--mode` | threshold | Active-feature mode (`threshold` / `topk`) |
| `--threshold` | 0.01 | Activation threshold |
| `--topk` | 100 | k for top-k mode |
| `--hf-filter` | None | Filter high-frequency features (e.g. `0.5`) |

`analysis.py` reads `results/surface_{N}.csv` and
`results/sae_features_{N}_L{layer}_{pooling}.npz` and prints aggregated
metrics, Spearman correlations between SAE and surface metrics, a sanity
check table, and saves distribution plots.

---

## Configuration (`src/config.py`)

| Variable | Default | Description |
|---|---|---|
| `N_SAMPLES` | 10 | Sentences per dataset (set to 1000 for a full run) |
| `BATCH_SIZE` | 16 | Recovery batch size |
| `SAE_LAYERS` | `[1..12]` | Layers to extract features for |
| `POOLING` | `"mean"` | Token pooling strategy |
| `OBSERVER_MODEL` | `"gpt2"` | HookedTransformer model |
| `SAE_RELEASE` | `"gpt2-small-res-jb"` | SAE release name in sae_lens |
| `DATASETS` | gutenberg + bnc_spoken | Paths to test files |
| `PERTURBATIONS` | partialReverse, localShuffle, wordHop | Active perturbations |
| `RESULTS_DIR` | `"results"` | Output directory |

To run on a subset of layers, edit `SAE_LAYERS` in `config.py` or pass
`--layers` on the command line (the CLI takes precedence).

---

## Datasets

| File | Description |
|---|---|
| `data/1k_gutenberg.test` | 1 000 sentences from Project Gutenberg (literary prose) |
| `data/1k_bnc_spoken.test` | 1 000 sentences from the British National Corpus (spoken) |

---

## Perturbations

| Name | Marker | Description |
|---|---|---|
| `partialReverse` | `🅁` | Splits at a random token position; reverses the suffix |
| `localShuffle` | — | Shuffles tokens within a sliding window of size 3 |
| `wordHop` | `🅂` / `🄿` | Moves a word to a new position (singular / plural marker) |

Marker tokens are inserted to signal the perturbation type to the recovery
model. They are stripped before perplexity computation and masked before
SAE pooling.

---

## Recovery models

Fine-tuned GPT-2 models hosted on HuggingFace (`the-amirhosein/…`):

| Condition | Model |
|---|---|
| gutenberg / partialReverse | `the-amirhosein/gutenberg-partialReverse` |
| gutenberg / localShuffle | `the-amirhosein/gutenberg-localShuffle-w3` |
| gutenberg / wordHop | `the-amirhosein/gutenberg-wordHop` |
| bnc_spoken / partialReverse | `the-amirhosein/bnc_spoken-partialReverse` |
| bnc_spoken / localShuffle | `the-amirhosein/bnc_spoken-localShuffle-w3` |
| bnc_spoken / wordHop | `the-amirhosein/bnc_spoken-wordHop` |

---

## Diagnostics

If you encounter CUDA out-of-bounds errors on the cluster, run:

```bash
CUDA_LAUNCH_BLOCKING=1 python src/diagnose.py --n 1000
```

This checks both tokenizers (slow vs fast GPT-2) for OOB token IDs on all
perturbed texts and tests `observer.to_tokens()` directly. With
`CUDA_LAUNCH_BLOCKING=1`, asynchronous CUDA errors surface at the correct
line rather than at an unrelated `.to(device)` call later in the run.

---

## Output files

| File | Produced by | Description |
|---|---|---|
| `results/surface_{N}.csv` | Phase 1 | Texts + all surface metrics, shared across layers |
| `results/sae_features_{N}_L{layer}_{pool}.npz` | Phase 2 | SAE feature arrays (`orig`, `imp`, `rec`) |
| `results/distributions_{N}_L{layer}_….png` | analysis.py | Delta-J and recovery rate histograms |
| `results/feature_set_metrics_{N}_L{layer}_….csv` | analysis.py | Per-sentence SAE metrics |

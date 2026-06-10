# Impossible Projects: SAE Feature Recovery Pipeline

This project investigates whether sparse autoencoder (SAE) features in GPT-2
are recoverable after deliberate syntactic perturbations. Sentences are
corrupted using locality-violating perturbations, passed through a fine-tuned
recovery model, and the resulting SAE feature vectors are compared to the
originals across all 12 residual stream layers.

---

## Project structure

```
Impossible_projects/
├── src/
│   ├── config.py            Central configuration (N_SAMPLES, layers, models, …)
│   ├── run.py               Pipeline entry point
│   ├── pipeline.py          Two-phase pipeline logic (surface + feature extraction)
│   ├── sae_features.py      Observer model, SAE loading, feature extraction + pooling
│   ├── recovery.py          Recovery model loading and batched generation
│   ├── metrics.py           Surface metrics: BLEU, BERTScore, dep F1, perplexity
│   ├── build_dataset.py     Combine surface CSV + feature npz files into dataset.csv
│   ├── plot.py              Generate all thesis figures from dataset.csv
│   ├── ablations.py         Config ablation study + marker removal check (n=50)
│   └── qualitative/         Experiment 4 — qualitative SAE feature analysis
│       ├── qualitative_manual.py  Export top features for manual Neuronpedia review
│       ├── qualitative_ai.py      AI-annotate features via Gemini
│       └── plot_qualitative.py    Generate feature category bar charts
├── utils/
│   ├── utils.py             Marker constants and tokenizer helpers
│   ├── reverse.py           partialReverse perturbation
│   ├── shuffle.py           localShuffle and fullShuffle perturbations
│   ├── hop.py               wordHop perturbation
│   ├── bleu.py              BLEU utilities
│   ├── exact_match.py       Exact match utilities
│   └── parsing.py           Dependency parsing utilities
├── data/
│   ├── 1k_gutenberg.test    Full 1 000-sentence Gutenberg test set
│   ├── 1k_bnc_spoken.test   Full 1 000-sentence BNC spoken test set
│   ├── gutenberg.test       Shorter development subset
│   └── bnc_spoken.test      Shorter development subset
├── fix_env.py               One-time environment patch (see Setup)
└── results/                 Pipeline output (gitignored large files)
    └── N{n}_{pooling}/      One subfolder per run configuration
        ├── surface.csv
        ├── features/
        │   └── L0.npz … L11.npz
        ├── dataset.csv
        └── figures/
            └── L{layer}/    One subfolder per focal layer (or "avg")
```

---

## How the pipeline works

The pipeline has two phases so that the expensive surface work (recovery,
BERTScore, perplexity, dependency parsing) is done only once. SAE feature
extraction can then be run or extended for individual layers without repeating
phase 1.

### Phase 1 — surface pipeline

For each `(dataset, perturbation)` condition:

1. Load up to `N_SAMPLES` sentences from `data/`.
2. Apply the perturbation to produce *impossible* texts.
3. Run the fine-tuned HuggingFace recovery model to produce *recovered* texts.
4. Compute surface metrics for each (orig / imp / rec) triple:
   - **BLEU** and **exact match**
   - **BERTScore F1** (bert-base-uncased, rescaled)
   - **Dependency F1** and **average dependency length (ADL)** via spaCy `en_core_web_trf`
   - **Perplexity** under GPT-2 (with and without markers stripped for the impossible condition)

Output: `results/N{n}_{pooling}/surface.csv`

**Checkpointing:** saved after every condition. If the job crashes mid-run,
re-running picks up from the last completed condition. Delete `surface.csv`
to start from scratch.

### Phase 2 — SAE feature extraction (per layer)

For each requested SAE layer:

1. Load the GPT-2 observer (`transformer_lens.HookedTransformer`) — shared across all layers.
2. Load the SAE for this layer (`gpt2-small-res-jb`, hook `blocks.{layer}.hook_resid_pre`).
3. For every row in `surface.csv`, run the observer on `original`, `impossible`,
   and `recovered` text and encode the residual stream activations through the SAE.
4. Pool token-level feature vectors to a sentence vector (mean / max / sum, set
   in `config.py`). BOS and perturbation marker token positions are excluded from pooling.
5. Compute SAE metrics: recovery rate, contamination rate, Jaccard similarities,
   ΔJ, magnitude-weighted variants, L2 distance, active feature counts.
6. Save the three feature matrices to `results/N{n}_{pooling}/features/L{layer}.npz`.

**Checkpointing:** skips any layer whose npz already exists. Re-running after
a crash only processes the remaining layers.

### Building the combined dataset

After running both phases, combine everything into one flat CSV:

```bash
python src/build_dataset.py
```

Output: `results/N{n}_{pooling}/dataset.csv` — one row per (sentence × layer),
containing all surface metrics and all SAE metrics side by side. This is the
input to `plot.py`.

Optional arguments:

```bash
python src/build_dataset.py --layers 3,6,9   # subset of layers
python src/build_dataset.py --layers all      # all 12 layers (default: SAE_LAYERS in config)
python src/build_dataset.py --threshold 0.05  # active-feature threshold (default: 0.01)
python src/build_dataset.py --topk 100        # use top-k instead of threshold
```

### Plotting

```bash
python src/plot.py                  # all figures, focal layer = median available layer
python src/plot.py --layer 6        # specify focal layer for per-layer figures
python src/plot.py --avg-layers     # average SAE metrics across all layers
python src/plot.py --show           # display figures interactively as well as saving
```

Output: `results/N{n}_{pooling}/figures/L{layer}/` (or `avg/`)

| Figure | Description |
|---|---|
| `replication_table.csv` | Surface metrics vs Mohammadi et al. values |
| `exp2_violin.png` | Recovery and contamination rate distributions per perturbation × dataset |
| `exp3_layer_dynamics.png` | J(O,I) and J(O,R) across all 12 layers |
| `recovery_contamination_by_layer.png` | Recovery and contamination rate per layer (appendix) |
| `jaccard_by_layer.png` | J(O,I) and J(O,R) per layer, all conditions |
| `appendix_wordhop_passthrough.png` | WordHop with vs without passthrough sentences |
| `scatter_recovery_vs_surface.png` | Recovery rate vs BLEU and Dep-F1 |
| `sentence_length_vs_recovery.png` | Recovery rate vs sentence length |
| `active_feature_counts_by_layer.png` | Mean active feature counts across layers |
| `lost_feature_distributions.png` | Distribution of n_lost per perturbation |
| `delta_j_distributions.png` | ΔJ distribution per perturbation |
| `weighted_vs_binary_recovery.png` | Magnitude-weighted vs binary recovery rate |

---

## Setup

All commands are run from the **repo root**.

### Install dependencies

Run these commands in order — the sequence matters:

```bash
pip install torch==2.7.1 torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip uninstall torchvision -y
pip install sae-lens==6.39.0
pip install transformers==4.53.1 tokenizers==0.21.2
pip install transformer-lens==3.0.0 --no-deps
python fix_env.py
```

> **PyTorch CUDA build:** pip's default index only has the CPU-only torch build.
> The first command installs the CUDA 12.6 version explicitly. If your GPU
> driver is too old for CUDA 12.6, use `cu124` and `torch==2.6.0` instead.

**Why the order matters:**

1. `requirements.txt` installs all stable packages (numpy, pandas, spacy, etc.)
2. `sae-lens==6.39.0` installs sae-lens and lets it pull in a compatible `transformers` version
3. `transformers==4.53.1 tokenizers==0.21.2` downgrades to the version required
   for correct GPT-2 recovery generation — this is the version the fine-tuned models were built against
4. `transformer-lens==3.0.0 --no-deps` installs transformer-lens while bypassing
   its declared `transformers>=4.56` constraint (it works with 4.53.1 after the patch in step 5)
5. `fix_env.py` patches transformer-lens to use `torch_dtype=` instead of `dtype=`
   when calling HuggingFace `from_pretrained()`, which is required for transformers
   4.53.1 compatibility. Safe to run multiple times.

> **Note:** if you have `tensorflow` installed in your environment, uninstall it
> before running the pipeline — it conflicts with the protobuf version used here:
> ```bash
> pip uninstall tensorflow tensorflow-estimator keras tensorboard -y
> ```

---

## Running the pipeline

All commands are run from the **repo root**.

### Full run (all perturbations, all layers)

```bash
python src/run.py
```

### Specific layers or perturbations

```bash
python src/run.py --layers 6
python src/run.py --layers 3,6,9
python src/run.py --layers all
python src/run.py --perturbation fullShuffle
python src/run.py --perturbation localShuffle,fullShuffle
```

### Run phases separately

```bash
python src/run.py --phase surface
python src/run.py --phase features --layers 6
python src/run.py --phase features --layers all
python src/run.py --phase features --perturbation fullShuffle --layers all
```

---

## Configuration (`src/config.py`)

| Variable | Default | Description |
|---|---|---|
| `N_SAMPLES` | `999` | Sentences per dataset |
| `BATCH_SIZE` | `4` | Recovery model batch size |
| `SAE_LAYERS` | `list(range(0, 12))` | Layers to extract features for (all 12) |
| `POOLING` | `"mean"` | Token pooling strategy (`"mean"` / `"max"` / `"sum"`) |
| `THRESHOLD_VALUE` | `0.01` | Activation threshold for binary feature sets |
| `OBSERVER_MODEL` | `"gpt2"` | HookedTransformer model name |
| `SAE_RELEASE` | `"gpt2-small-res-jb"` | SAE release name in SAELens |
| `RESULTS_DIR` | `"results/N{n}_{pooling}"` | Output directory (computed) |

---

## Datasets

| File | N | Description |
|---|---|---|
| `data/1k_gutenberg.test` | 1 000 | Project Gutenberg (literary prose) |
| `data/1k_bnc_spoken.test` | 1 000 | British National Corpus (spoken English) |

Sentences with fewer than 3 words are filtered out during loading.

---

## Perturbations

| Name | Marker | Description |
|---|---|---|
| `wordHop` | `🅂` / `🄿` | Inserts a singular/plural marker at a fixed distance after the verb; word order unchanged |
| `partialReverse` | `🅁` | Splits at a random position; reverses all tokens after the split |
| `localShuffle` | — | Shuffles tokens within a sliding window of size 3 |
| `fullShuffle` | — | Randomly shuffles all tokens in the sentence |

Perturbations are ordered above by increasing severity of locality violation.
Marker tokens are inserted to signal the perturbation type to the recovery
model. They are excluded from SAE pooling and stripped before perplexity
computation.

---

## Recovery models

Fine-tuned GPT-2 models hosted on HuggingFace. The model repos do not ship a
valid tokenizer, so `recovery.py` reconstructs the correct tokenizer from the
model's vocab size (50257 → no markers, 50258 → `🅁`, 50259 → `🅂` + `🄿`).

| Dataset | Perturbation | Model |
|---|---|---|
| gutenberg | partialReverse | `the-amirhosein/gutenberg-partialReverse` |
| gutenberg | localShuffle | `the-amirhosein/gutenberg-localShuffle-w3` |
| gutenberg | wordHop | `the-amirhosein/gutenberg-wordHop` |
| gutenberg | fullShuffle | `amirhoseinMhmD/gutenberg-fullshuffle-s57` |
| bnc_spoken | partialReverse | `the-amirhosein/bnc_spoken-partialReverse` |
| bnc_spoken | localShuffle | `the-amirhosein/bnc_spoken-localShuffle-w3` |
| bnc_spoken | wordHop | `the-amirhosein/bnc_spoken-wordHop` |
| bnc_spoken | fullShuffle | `amirhoseinMhmD/bnc_spoken-fullShuffle-s57` |

---

## Output files

| File | Produced by | Description |
|---|---|---|
| `results/N{n}_{pool}/surface.csv` | Phase 1 | Texts + surface metrics, one row per sentence × condition |
| `results/N{n}_{pool}/features/L{layer}.npz` | Phase 2 | SAE feature arrays (`orig`, `imp`, `rec`) per layer |
| `results/N{n}_{pool}/dataset.csv` | `build_dataset.py` | Combined flat CSV, one row per sentence × layer |
| `results/N{n}_{pool}/figures/L{layer}/` | `plot.py` | All thesis figures for the given focal layer |

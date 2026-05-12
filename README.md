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
├── src/
│   ├── config.py          Central configuration (N_SAMPLES, layers, datasets, …)
│   ├── run.py             Pipeline entry point
│   ├── pipeline.py        Two-phase pipeline logic (surface + feature extraction)
│   ├── sae_features.py    Observer model, SAE loading, feature extraction + pooling
│   ├── recovery.py        Recovery model loading and batched generation
│   ├── data_utils.py      Dataset loading and perturbation helpers
│   ├── metrics.py         Surface metrics: BLEU, BERTScore, dep F1, perplexity
│   ├── build_dataset.py   Combine surface CSV + feature npz files into dataset.csv
│   ├── plot.py            Generate all thesis figures from dataset.csv
│   └── analysis.py        Per-layer diagnostic tool (single-layer exploration)
├── utils/
│   ├── utils.py           Marker constants and tokenizer helpers
│   ├── reverse.py         partialReverse perturbation
│   ├── shuffle.py         localShuffle perturbation
│   └── hop.py             wordHop perturbation
├── data/
│   ├── 1k_gutenberg.test
│   └── 1k_bnc_spoken.test
└── results/               Pipeline output (gitignored large files)
    └── N{n}_{pooling}/    One subfolder per run configuration
        ├── surface.csv
        ├── features/
        │   ├── L1.npz … L12.npz
        ├── dataset.csv
        └── figures/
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

**Checkpointing:** saved after every condition. If the job crashes mid-run, re-running picks up from the last completed condition. Delete `surface.csv` to start from scratch.

### Phase 2 — SAE feature extraction (per layer)

For each requested SAE layer:

1. Load the GPT-2 observer (`transformer_lens.HookedTransformer`) — shared across all layers.
2. Load the SAE for this layer (`gpt2-small-res-jb`, hook `blocks.{layer}.hook_resid_pre`).
3. For every row in `surface.csv`, run the observer on `original`, `impossible`, and `recovered` text and encode the residual stream activations through the SAE.
4. Pool token-level feature vectors to a sentence vector (mean / max / sum, set in `config.py`). BOS and marker token positions are excluded from pooling.
5. Save the three feature matrices to `results/N{n}_{pooling}/features/L{layer}.npz`.

**Checkpointing:** skips any layer whose npz already exists. Re-running after a crash only processes the remaining layers.

### Building the combined dataset

After running both phases, combine everything into one flat CSV:

```bash
python src/build_dataset.py
```

Output: `results/N{n}_{pooling}/dataset.csv` — one row per (sentence × layer), containing all surface metrics and all SAE metrics side by side. This is the input to `plot.py` and any downstream modelling.

Optional arguments:

```bash
python src/build_dataset.py --layers 3,6,9,12   # subset of layers
python src/build_dataset.py --layers all         # all 12 layers
python src/build_dataset.py --threshold 0.05     # active-feature threshold (default 0.01)
python src/build_dataset.py --topk 100           # use top-k instead of threshold
```

### Plotting

```bash
python src/plot.py              # all figures, focal layer = median available layer
python src/plot.py --layer 6   # specify focal layer for per-layer figures
python src/plot.py --no-show   # save without displaying (use on cluster)
```

Output: `results/N{n}_{pooling}/figures/`

| Figure | Description |
|---|---|
| `replication_table.csv` | Our surface metrics vs Mohammadi et al. values |
| `recovery_contamination_by_layer.png` | Recovery and contamination rate across layers |
| `jaccard_by_layer.png` | J(O,I) and J(O,R) across layers |
| `correlation_heatmap.png` | Spearman ρ between SAE and surface metrics |
| `recovery_distributions.png` | Violin plots of recovery rate per perturbation |
| `scatter_recovery_vs_surface.png` | Recovery rate vs BLEU and Dep-F1, coloured by perturbation |

To add Mohammadi et al. paper values to the replication table, fill in the `MOHAMMADI` dict at the top of `plot.py`.

---

## Running the pipeline

All commands are run from the **repo root**.

### Full run

```bash
python src/run.py
```

### Specific layers only

```bash
python src/run.py --layers 6
python src/run.py --layers 3,6,9
python src/run.py --layers all        # all 12 layers (1–12)
```

### Run phases separately

```bash
python src/run.py --phase surface
python src/run.py --phase features --layers 6
python src/run.py --phase features --layers all
```

### Single-layer diagnostic

`analysis.py` is a development tool for quickly inspecting one layer's output.
It prints aggregated metrics, Spearman correlations, and saves distribution
plots. It reads directly from the npz and surface CSV — no dataset.csv needed.

```bash
python src/analysis.py --layer 6
python src/analysis.py --layer 6 --mode topk --topk 100 --hf-filter 0.5
```

| Argument | Default | Description |
|---|---|---|
| `--layer` | 6 | SAE layer to analyse |
| `--n` | 1000 | N_SAMPLES used when running the pipeline |
| `--pooling` | mean | Pooling strategy |
| `--mode` | threshold | Active-feature mode (`threshold` / `topk`) |
| `--threshold` | 0.01 | Activation threshold |
| `--topk` | 100 | k for top-k mode |
| `--hf-filter` | None | Filter high-frequency features (e.g. `0.5`) |

---

## Configuration (`src/config.py`)

| Variable | Default | Description |
|---|---|---|
| `N_SAMPLES` | 100 | Sentences per dataset |
| `BATCH_SIZE` | 16 | Recovery batch size |
| `SAE_LAYERS` | `[3, 6]` | Layers to extract features for (override with `--layers`) |
| `POOLING` | `"mean"` | Token pooling strategy (`mean` / `max` / `sum`) |
| `OBSERVER_MODEL` | `"gpt2"` | HookedTransformer model |
| `SAE_RELEASE` | `"gpt2-small-res-jb"` | SAE release name in sae_lens |
| `RESULTS_DIR` | `"results/N{n}_{pooling}"` | Output directory (computed from N_SAMPLES and POOLING) |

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
model. They are excluded from SAE pooling and stripped before perplexity
computation.

---

## Recovery models

Fine-tuned GPT-2 models hosted on HuggingFace (`the-amirhosein/…`).
The model repos do not ship a valid tokenizer, so `recovery.py` reconstructs
the correct tokenizer from the model's vocab size (50257 → no markers,
50258 → `🅁`, 50259 → `🅂` + `🄿`).

| Condition | Model |
|---|---|
| gutenberg / partialReverse | `the-amirhosein/gutenberg-partialReverse` |
| gutenberg / localShuffle | `the-amirhosein/gutenberg-localShuffle-w3` |
| gutenberg / wordHop | `the-amirhosein/gutenberg-wordHop` |
| bnc_spoken / partialReverse | `the-amirhosein/bnc_spoken-partialReverse` |
| bnc_spoken / localShuffle | `the-amirhosein/bnc_spoken-localShuffle-w3` |
| bnc_spoken / wordHop | `the-amirhosein/bnc_spoken-wordHop` |

---

## Output files

| File | Produced by | Description |
|---|---|---|
| `results/N{n}_{pool}/surface.csv` | Phase 1 | Texts + surface metrics, one row per sentence × condition |
| `results/N{n}_{pool}/features/L{layer}.npz` | Phase 2 | SAE feature arrays (`orig`, `imp`, `rec`) per layer |
| `results/N{n}_{pool}/dataset.csv` | build_dataset.py | Combined flat CSV, one row per sentence × layer |
| `results/N{n}_{pool}/figures/` | plot.py | All thesis figures |
| `results/N{n}_{pool}/analysis/L{layer}/` | analysis.py | Per-layer diagnostic plots and metrics CSV |

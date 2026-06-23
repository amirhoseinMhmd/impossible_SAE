# Impossible Projects: SAE Feature Recovery Pipeline

Investigates whether SAE features in GPT-2 are recoverable after locality-violating perturbations. Sentences are corrupted, passed through a fine-tuned recovery model, and SAE feature vectors are compared across all 12 residual stream layers.

---

## Project structure

```
src/
├── config.py             Central configuration
├── run.py                Pipeline entry point
├── pipeline.py           Two-phase pipeline (surface + features)
├── sae_features.py       Observer model, SAE loading, feature extraction
├── recovery.py           Recovery model loading and batched generation
├── metrics.py            Surface metrics (BLEU, dep F1, perplexity, …)
├── build_dataset.py      Combine surface.csv + L*.npz into dataset.csv
├── plot.py               Generate all thesis figures
├── ablations.py          Config ablation study + marker removal check
├── fix_env.py            One-time environment patch (see Setup)
└── qualitative/
    ├── qualitative_manual.py   Select top LOST/RECOVERED features per layer group
    ├── stage1_fetch.py         Fetch max-activating examples from Neuronpedia
    ├── stage2_fewshot.py       LLM few-shot feature categorisation
    ├── stage3_agreement.py     Inter-annotator agreement (Cohen's κ, Fleiss' κ)
    ├── run_annotators.py       Run stages 1–3 in sequence
    ├── stage4_plot.py          Heatmap of feature categories by layer group
    ├── _llm.py                 LLM client helpers
    ├── config.py               Qualitative pipeline config (models, paths)
    ├── codebook.yaml           6-category annotation scheme
    └── assign_fewshot.txt      Few-shot prompt template
utils/
├── utils.py / reverse.py / shuffle.py / hop.py   Perturbation implementations
data/
├── 1k_gutenberg.test       1 000-sentence Gutenberg test set
├── 1k_bnc_spoken.test      1 000-sentence bnc_spoken test set
└── human_annotations.csv   Manual feature annotations (shot + test split)
results/                    Pipeline output (gitignored)
└── N{n}_{pooling}/
    ├── surface.csv
    ├── features/L0.npz … L11.npz
    ├── dataset.csv
    └── figures/
```

---

## Pipeline

### Phase 1 — surface (`surface.csv`)

Applies perturbations, runs recovery models, computes BLEU, EM, BERTScore, Dep-F1, ADL, and perplexity for every sentence. Checkpointed per condition.

### Phase 2 — features (`L{layer}.npz`)

Runs the GPT-2 observer with TransformerLens, encodes residual stream activations at `hook_resid_pre` through the layer's pretrained SAE, and saves the three feature matrices (`orig`, `imp`, `rec`). Checkpointed per layer.

### Qualitative pipeline

```
qualitative_manual.py   →   stage1_fetch.py   →   stage2_fewshot.py   →   stage3_agreement.py   →   stage4_plot.py
(select features)           (Neuronpedia API)      (LLM annotation)        (κ scores)                 (heatmap)
```

---

## Setup

Run in order — sequence matters:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows (bash); use .venv/bin/activate on Linux/macOS
pip install torch==2.7.1 torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip uninstall torchvision -y
pip install sae-lens==6.39.0
pip install transformers==4.53.1 tokenizers==0.21.2
pip install transformer-lens==3.0.0 --no-deps
python src/fix_env.py
```

`fix_env.py` patches TransformerLens to work with transformers 4.53.1. For CUDA <12.6 use `cu124` and `torch==2.6.0`.

---

## Usage

All commands from repo root.

```bash
# Full run
python src/run.py

# Specific layers or perturbations
python src/run.py --layers 6
python src/run.py --layers 3,6,9
python src/run.py --perturbation fullShuffle

# Phases separately
python src/run.py --phase surface
python src/run.py --phase features --layers all

# Build combined dataset and plot
python src/build_dataset.py
python src/plot.py

# Qualitative pipeline (requires NVIDIA_API_KEY env var for LLM calls)
python src/qualitative/qualitative_manual.py --perturbation partialReverse localShuffle
python src/qualitative/run_annotators.py
python src/qualitative/stage4_plot.py
```

---

## Configuration (`src/config.py`)

| Variable | Default | Description |
|---|---|---|
| `N_SAMPLES` | `999` | Sentences per dataset |
| `SAE_LAYERS` | `range(0,12)` | Layers to extract |
| `POOLING` | `"mean"` | Token pooling (`mean` / `max` / `sum`) |
| `THRESHOLD_VALUE` | `0.01` | Binary activation threshold |
| `OBSERVER_MODEL` | `"gpt2"` | HookedTransformer model |
| `SAE_RELEASE` | `"gpt2-small-res-jb"` | SAELens release |

---

## Perturbations

| Name | Marker | Description |
|---|---|---|
| `wordHop` | `🅂`/`🄿` | Inserts agreement marker 4 words after verb; order unchanged |
| `partialReverse` | `🅁` | Reverses all tokens after a random split point |
| `localShuffle` | — | Shuffles tokens within a window of size 3 |
| `fullShuffle` | — | Deterministic full shuffle (seed=57) |

Ordered by increasing locality violation. Markers are excluded from SAE pooling.

---

## Recovery models (HuggingFace)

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
| `results/.../surface.csv` | Phase 1 | Texts + surface metrics |
| `results/.../features/L{n}.npz` | Phase 2 | SAE feature arrays per layer |
| `results/.../dataset.csv` | `build_dataset.py` | Flat CSV (sentence × layer) |
| `results/.../figures/` | `plot.py` | All thesis figures |
| `results/.../figures/.../wordhop_passthrough_table.csv` | `plot.py` | WordHop passthrough metrics |
| `results/qualitative_annotator/feature_examples.json` | `stage1_fetch.py` | Neuronpedia activation examples |
| `results/qualitative_annotator/labels_*.csv` | `stage2_fewshot.py` | LLM category labels |
| `results/qualitative_annotator/agreement_report.json` | `stage3_agreement.py` | Full agreement report |
| `results/qualitative_annotator/kappa_scores.csv` | `stage3_agreement.py` | κ scores (flat CSV) |
| `results/qualitative_annotator/confusion_matrix.png` | `stage3_agreement.py` | Human vs. model confusion matrix |

# Do Sparse Autoencoder Features Add to Text Overlap?

Code for a study of what sparse autoencoder (SAE) features tell us about a text beyond
what the text itself already shows.

We take English sentences, perturb them into "impossible language", and let fine-tuned GPT-2 models
recover the original. A frozen observer model with pretrained SAEs then reads all three versions:

```
Original (O) ──perturb──> Perturbed (I) ──recovery model──> Recovered (R)
     │                         │                                 │
     └───────────── frozen GPT-2 + SAE, layers 0–11 ─────────────┘
                               │
                 active feature sets O, I, R per layer
```

| Term | Definition | Meaning |
|---|---|---|
| Lost | `O \ I` | features the perturbation removed |
| Noise | `I \ O` | features the perturbation introduced |
| Recovery rate | share of Lost that is active in R | how much came back |
| Contamination rate | share of Noise that is active in R | how much damage remains |
| `J(O,I)`, `J(O,R)` | Jaccard overlap | similarity of two feature sets |

A feature is active if its activation, averaged over the tokens of the sentence, exceeds 0.01.
The start token and the perturbation markers are left out of that average.

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Reproducing the results](#reproducing-the-results)
- [Figures and summaries](#figures-and-summaries)
- [Which script makes which result](#which-script-makes-which-result)
- [Data, perturbations and models](#data-perturbations-and-models)

## Repository layout

```
data/       test sentences and the human feature annotations
utils/      the four perturbations and shared text helpers
src/        pipeline, analyses and plots (one script per analysis)
  qualitative/   feature categorization by a human and two LLMs
tests/      check that the perturbation markers are masked
results/    outputs, one folder per run (created by the scripts, not in git)
```

Every analysis script starts with a docstring that explains its question, method and outputs.

### The two runs

The original PartialReverse code puts a space between all tokens, which changes how the observer
tokenizes the text. We therefore ran the observer twice:

| Folder | PartialReverse as read by the observer | Use |
|---|---|---|
| `results/N999_mean_joined/` | tokens joined back into normal text | **main results** |
| `results/N999_mean/` | tokens separated by spaces | comparison, and source of the other perturbations |

The other three perturbations have the same text in both runs, so some GPU experiments were repeated
for PartialReverse only. Files ending in `_merged.csv` combine the two: PartialReverse from the
joined run, everything else from `N999_mean`.

Main files in a run folder:

| File | One row per | Contents |
|---|---|---|
| `surface.csv` | sentence × perturbation | the three texts, BLEU, exact match, BERTScore, Dep-F1, perplexity |
| `features/L*.npz` | – | SAE activations (about 1.3 GB) |
| `dataset.csv` | sentence × perturbation × layer | the text metrics plus all SAE metrics |

## Setup

The order matters, because `sae-lens` and `transformer-lens` conflict with the pinned `transformers`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: source .venv/Scripts/activate
pip install torch==2.7.1 torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip uninstall torchvision -y
pip install sae-lens==6.39.0
pip install transformers==4.53.1 tokenizers==0.21.2
pip install transformer-lens==3.0.0 --no-deps
python src/fix_env.py              # makes transformer-lens work with transformers 4.53.1
python -m nltk.downloader wordnet  # only for synonym_control.py
```

- On a machine without CUDA, install torch with `pip install torch==2.7.1 torchaudio`.
- For older CUDA drivers, use `torch==2.6.0` with `cu124`.

Some steps need access to an external service:

| Step | Needs |
|---|---|
| Recovery (step 1 below) | `cp .env.example .env`, then fill in `RECOVERY_MODEL_SOURCE` |
| Gemma-2 observer and cross-lingual analysis | a Hugging Face login with access to `google/gemma-2-2b` and `google/gemma-2-9b` |
| LLM feature annotation | `cp .env.example .env`, then fill in `NVIDIA_API_KEY` |

Once step 1 below has written `results/N999_mean/surface.csv`, check that the markers are masked:

```bash
python tests/test_keep_mask.py
```

## Reproducing the results

Run everything from the repository root. Steps 1 to 3 need a GPU.

**1. Perturb, recover and extract features**

```bash
python src/run.py                    # writes surface.csv and features/L*.npz
python src/build_dataset.py          # combines them into dataset.csv
```

Finished conditions and layers are saved, so an interrupted run can be restarted. To run a part only:

```bash
python src/run.py --phase surface --perturbation fullShuffle
python src/run.py --phase features --layers 3,6,9
```

**2. Build the main run with joined PartialReverse text**

```bash
python src/join_perturbed.py         # writes N999_mean_joined/surface.csv
export RESULTS_DIR=results/N999_mean_joined
python src/run.py --phase features   # GPU
python src/build_dataset.py
```

**3. Run the GPU experiments** with the settings of the paper. Run only the ones you need; the
[tables below](#which-script-makes-which-result) say what each one is for.

On the space-separated run, for all perturbations:

```bash
export RESULTS_DIR=results/N999_mean
python src/null_baselines.py --n 300
python src/null_calibration.py --n 200
python src/causal_patching.py --n 200 --k-ctrl 5
python src/causal_controls.py --n 200
python src/oracle_decomposition.py --n 200
python src/observer_replication.py --n 500
python src/causal_recovery_model.py --n 100 --alphas 0.5,2
```

On the joined run, where the first five need PartialReverse only:

```bash
export RESULTS_DIR=results/N999_mean_joined
python src/null_calibration.py --n 200 --perturbations partialReverse
python src/causal_patching.py --n 200 --k-ctrl 5 --perturbations partialReverse
python src/causal_controls.py --n 200 --perturbations partialReverse
python src/oracle_decomposition.py --n 200 --perturbations partialReverse
python src/observer_replication.py --n 500 --perturbations partialReverse
python src/merge_runs.py             # writes the *_merged.csv files

python src/ablations.py
python src/synonym_control.py --n 600
python src/raw_baseline_v2.py
python src/gemma_observer.py
```

The cross-lingual analysis does not depend on either run:

```bash
python src/crosslingual_overlap.py --model gemma-2-2b
python src/crosslingual_overlap.py --model gemma-2-9b
python src/crosslingual_summary.py
```

**4. Run the text baselines and summaries** (CPU)

```bash
python src/text_baselines.py         # first: the next three read its output
python src/paper_stats.py
python src/contamination_validity.py
python src/heldout_depf1.py
```

**5. Make the [figures](#figures-and-summaries).**

> `localShuffle` has no fixed seed, so a new run gives slightly different LocalShuffle texts and numbers
> than the paper. To match the paper exactly, start from its `surface.csv` (available from the authors)
> and continue with `python src/run.py --phase features`.

## Figures and summaries

These run on a laptop once `dataset.csv` and the CSVs of the experiments exist:

```bash
export RESULTS_DIR=results/N999_mean_joined   # the run used in the paper

python src/paper_stats.py      # condition means and rank agreement
python src/plot.py             # main figures
python src/plot_rescaled.py    # layer profiles rescaled to chance level
```

`plot_rescaled.py` also needs `null_baselines.csv` in the same folder. It uses only Original texts, so the
file from `results/N999_mean/` can be copied over.

> **Set `RESULTS_DIR`.** Without it, most scripts use `results/N999_mean`, which is not the
> main run of the paper. See [the two runs](#the-two-runs).

## Which script makes which result

All scripts are in `src/`. GPU means that the script runs a language model.

**SAE features compared with text overlap**

| Question | Script | Runs on |
|---|---|---|
| Do SAE rates follow bigram overlap? | `text_baselines.py`, `paper_stats.py` | CPU |
| Does contamination predict syntactic quality (Dep-F1)? | `contamination_validity.py`, `heldout_depf1.py` | CPU |
| Do SAE features do better than raw activations? | `raw_baseline_v2.py` | GPU |
| What do the rates look like at chance level? | `null_calibration.py` | GPU |
| Is the recovery rate saturated? | `recovery_saturation.py` | CPU |
| Do threshold, pooling or marker mask matter? | `ablations.py` | GPU |
| Does joining the PartialReverse tokens matter? | `compare_joined.py` | CPU |

**Overlap across layers**

| Question | Script | Runs on |
|---|---|---|
| How do minimal edits and unrelated sentences behave? | `null_baselines.py`, `plot_rescaled.py` | GPU |
| Does a synonym cause the same decline? | `synonym_control.py` | GPU |
| Do the metrics hold on inexact outputs only? | `robustness_analysis.py` (reads `raw_baseline.py`) | CPU |

**Steering**

| Question | Script | Runs on |
|---|---|---|
| Does restoring Lost or removing Noise repair the state? | `causal_patching.py`, `plot_causal.py` | GPU |
| Is the effect specific to the sentence? | `causal_controls.py` | GPU |
| What does the full correction consist of? | `oracle_decomposition.py` | GPU |
| Combine the two runs | `merge_runs.py` | CPU |
| Do the features drive the recovery model itself? | `causal_recovery_model.py` | GPU |

The steering figure reads the merged file:

```bash
python src/plot_causal.py --csv results/N999_mean_joined/causal_patching_v21_merged.csv \
    --out results/N999_mean_joined/figures/exp5_dose_response.png
```

**Other models and tasks**

| Question | Script | Runs on |
|---|---|---|
| Same results with Pythia-70M? | `observer_replication.py` | GPU |
| Same results with Gemma-2-2B? | `gemma_observer.py`, then `gemma_summary.py` | GPU |
| Does calibration change a cross-lingual analysis? | `crosslingual_overlap.py`, then `crosslingual_summary.py` | GPU |

**Feature categories** (exploratory, in `src/qualitative/`)

```bash
python src/qualitative/qualitative_manual.py --dataset gutenberg --perturbation partialReverse localShuffle
# label the new rows in data/human_annotations.csv by hand, then:
python src/qualitative/run_annotators.py
```

`qualitative_manual.py` adds the most frequently lost features to the annotation file (it needs
`features/L*.npz`). `run_annotators.py` fetches example texts from Neuronpedia, lets two LLMs label the
features, computes the agreement (Cohen's and Fleiss' κ) and plots the categories. The category
definitions are in `codebook.yaml`, and the output goes to `results/qualitative_annotator/`.

## Data, perturbations and models

**Data.** English sentences from Gutenberg (999) and the spoken BNC (759), in `data/`.

**Perturbations**, from the mildest to the most severe:

| Name | What it does | Marker |
|---|---|---|
| `wordHop` | replaces a verb by its lemma and puts an agreement marker four words later | 🅂 / 🄿 |
| `partialReverse` | reverses all tokens after a random position | 🅁 |
| `localShuffle` | shuffles tokens within windows of three | – |
| `fullShuffle` | shuffles all tokens (seed 57) | – |

**Recovery models.** One fine-tuned GPT-2 per dataset and perturbation, downloaded from Hugging Face.
Their names are in `MODELS` in `src/config.py`. Set the account (or a local folder with the models) as
`RECOVERY_MODEL_SOURCE` in `.env`.

**Observers.** GPT-2 small with `gpt2-small-res-jb` SAEs (main), Pythia-70M-deduped, and Gemma-2 with
Gemma Scope.

**Settings.** Edit `src/config.py` to change the sample size, layers, pooling, threshold or observer.
`RESULTS_DIR` can also be set as an environment variable, as above.

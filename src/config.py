import os

N_SAMPLES  = 999
BATCH_SIZE = 4

OBSERVER_MODEL = "gpt2"
SAE_RELEASE    = "gpt2-small-res-jb"
POOLING        = "mean"   # "mean" | "max" | "sum"

# Layers to run feature extraction on.
# Single layer:  SAE_LAYERS = [6]
# Specific set:  SAE_LAYERS = [3, 6, 9, 11]
# All layers:    SAE_LAYERS = list(range(0, 12))
SAE_LAYERS = list(range(0, 12))

# Analysis thresholds 
THRESHOLD_VALUE = 0.01
ACTIVE_MODE     = "threshold"   # "threshold" or "topk"
TOPK            = 100
HF_FILTER_PCT   = None

DATASETS = {
    "gutenberg":  "data/1k_gutenberg.test",
    "bnc_spoken": "data/1k_bnc_spoken.test",
}
PERTURBATIONS = ["partialReverse", "localShuffle", "wordHop", "fullShuffle"]
MODELS = {
    ("gutenberg",  "partialReverse"): "the-amirhosein/gutenberg-partialReverse",
    ("gutenberg",  "localShuffle"):   "the-amirhosein/gutenberg-localShuffle-w3",
    ("gutenberg",  "wordHop"):        "the-amirhosein/gutenberg-wordHop",
    ("gutenberg",  "fullShuffle"):    "amirhoseinMhmD/gutenberg-fullshuffle-s57",
    ("bnc_spoken", "partialReverse"): "the-amirhosein/bnc_spoken-partialReverse",
    ("bnc_spoken", "localShuffle"):   "the-amirhosein/bnc_spoken-localShuffle-w3",
    ("bnc_spoken", "wordHop"):        "the-amirhosein/bnc_spoken-wordHop",
    ("bnc_spoken", "fullShuffle"):    "amirhoseinMhmD/bnc_spoken-fullShuffle-s57",
}
RESULTS_BASE = "results"   
# Per-run subfolder: results/N{n}_{pooling}/
RESULTS_DIR  = f"{RESULTS_BASE}/N{N_SAMPLES}_{POOLING}"
# Override for variant runs, e.g. RESULTS_DIR=results/N999_mean_joined (see src/join_perturbed.py)
RESULTS_DIR  = os.environ.get("RESULTS_DIR", RESULTS_DIR)

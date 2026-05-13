N_SAMPLES  = 999
BATCH_SIZE = 16

OBSERVER_MODEL = "gpt2"
SAE_RELEASE    = "gpt2-small-res-jb"
POOLING        = "mean"   # "mean" | "max" | "sum"

# Layers to run feature extraction on.
# gpt2-small-res-jb has SAEs for blocks.0–blocks.11 (hook_resid_pre), i.e. layers 0–11.
# Layer 12 exists in the release but is blocks.11.hook_resid_post (different hook).
# Single layer:  SAE_LAYERS = [6]
# Specific set:  SAE_LAYERS = [3, 6, 9, 11]
# All layers:    SAE_LAYERS = list(range(0, 12))
SAE_LAYERS = list(range(0, 12)) 

# Analysis thresholds (used by analysis.py)
THRESHOLD_VALUE = 0.01
ACTIVE_MODE     = "threshold"   # "threshold" | "topk"
TOPK            = 100
HF_FILTER_PCT   = None

DATASETS = {
    "gutenberg":  "data/1k_gutenberg.test",
    "bnc_spoken": "data/1k_bnc_spoken.test",
}
PERTURBATIONS = ["partialReverse", "localShuffle", "wordHop"]
MODELS = {
    ("gutenberg",  "partialReverse"): "the-amirhosein/gutenberg-partialReverse",
    ("gutenberg",  "localShuffle"):   "the-amirhosein/gutenberg-localShuffle-w3",
    ("gutenberg",  "wordHop"):        "the-amirhosein/gutenberg-wordHop",
    ("bnc_spoken", "partialReverse"): "the-amirhosein/bnc_spoken-partialReverse",
    ("bnc_spoken", "localShuffle"):   "the-amirhosein/bnc_spoken-localShuffle-w3",
    ("bnc_spoken", "wordHop"):        "the-amirhosein/bnc_spoken-wordHop",
}
RESULTS_BASE = "results"   # top-level results folder
# Per-run subfolder: results/N{n}_{pooling}/
# Computed here so pipeline.py and analysis.py can import it directly.
RESULTS_DIR  = f"{RESULTS_BASE}/N{N_SAMPLES}_{POOLING}"

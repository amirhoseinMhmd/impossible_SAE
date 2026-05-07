N_SAMPLES  = 100
BATCH_SIZE = 16

OBSERVER_MODEL = "gpt2"
SAE_RELEASE    = "gpt2-small-res-jb"
POOLING        = "mean"   # "mean" | "max" | "sum"

# Layers to run feature extraction on.
# Single layer:  SAE_LAYERS = [6]
# Specific set:  SAE_LAYERS = [3, 6, 9, 12]
# All layers:    SAE_LAYERS = list(range(1, 13))
SAE_LAYERS = [3,6]  # smoke test: single layer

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
